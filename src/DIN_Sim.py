# =========================================================================
# DIN officiel + scores de similarité multimodale (idée personnelle)
# Même architecture que le DIN de la baseline (attention sur l'historique),
# + 5 scores de similarité cosinus entre l'embedding multimodal (item_emb_d128) de la vidéo
#   cible et celui des vidéos de l'historique : max, moyenne, top-5, 16 plus récentes, part > 0.5.
# Les scores sont calculés DANS le modèle à partir des embeddings gelés (aucune feature externe).
# =========================================================================
import torch
from torch import nn
import torch.nn.functional as F
from fuxictr.pytorch.models import BaseModel
from fuxictr.pytorch.layers import FeatureEmbedding, MLP_Block, DIN_Attention, Dice
from fuxictr.utils import not_in_whitelist


class DIN_Sim(BaseModel):
    def __init__(self, feature_map, model_id="DIN_Sim", gpu=-1,
                 dnn_hidden_units=[512, 128, 64], dnn_activations="ReLU",
                 attention_hidden_units=[64], attention_hidden_activations="Dice",
                 attention_output_activation=None, attention_dropout=0,
                 learning_rate=1e-3, embedding_dim=10, net_dropout=0, batch_norm=False,
                 din_use_softmax=False, use_similarity=True, sim_recent=16, sim_hidden=32,
                 accumulation_steps=1, embedding_regularizer=None, net_regularizer=None, **kwargs):
        super(DIN_Sim, self).__init__(feature_map, model_id=model_id, gpu=gpu,
                                      embedding_regularizer=embedding_regularizer,
                                      net_regularizer=net_regularizer, **kwargs)
        if isinstance(dnn_activations, str) and dnn_activations.lower() == "dice":
            dnn_activations = [Dice(units) for units in dnn_hidden_units]
        self.feature_map = feature_map
        self.embedding_dim = embedding_dim
        self.item_info_dim = 0
        for feat, spec in self.feature_map.features.items():
            if spec.get("source") == "item":
                self.item_info_dim += spec.get("embedding_dim", embedding_dim)
        self.accumulation_steps = accumulation_steps
        self.use_similarity = use_similarity in [True, "True", "true", 1]
        self.sim_recent = sim_recent
        self.embedding_layer = FeatureEmbedding(feature_map, embedding_dim)
        self.attention_layers = DIN_Attention(self.item_info_dim, attention_units=attention_hidden_units,
                                              hidden_activations=attention_hidden_activations,
                                              output_activation=attention_output_activation,
                                              dropout_rate=attention_dropout, use_softmax=din_use_softmax)
        sim_out_dim = 0
        if self.use_similarity:
            self.sim_layer = nn.Sequential(nn.Linear(5, sim_hidden), nn.ReLU())
            sim_out_dim = sim_hidden
        input_dim = feature_map.sum_emb_out_dim() + self.item_info_dim + sim_out_dim
        self.dnn = MLP_Block(input_dim=input_dim, output_dim=1, hidden_units=dnn_hidden_units,
                             hidden_activations=dnn_activations, output_activation=self.output_activation,
                             dropout_rates=net_dropout, batch_norm=batch_norm)
        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        self.model_to_device()

    def similarity_features(self, raw_emb, mask):
        # raw_emb : [B, L+1, D] (dernière position = vidéo cible) ; mask : [B, L] 1 = vraie vidéo, 0 = padding
        cible = F.normalize(raw_emb[:, -1, :], dim=-1)
        historique = F.normalize(raw_emb[:, :-1, :], dim=-1)
        sims = (historique * cible.unsqueeze(1)).sum(-1)
        valide = mask > 0
        nb = valide.sum(1).clamp(min=1).float()
        sims_ignores = sims.masked_fill(~valide, -1.0)
        s_max = sims_ignores.max(1).values
        s_moy = (sims * valide).sum(1) / nb
        s_top = sims_ignores.topk(min(5, sims.shape[1]), dim=1).values.mean(1)
        recents = valide[:, -self.sim_recent:]
        s_rec = (sims[:, -self.sim_recent:] * recents).sum(1) / recents.sum(1).clamp(min=1).float()
        s_haut = ((sims > 0.5) & valide).sum(1).float() / nb
        feats = torch.stack([s_max, s_moy, s_top, s_rec, s_haut], dim=-1)
        return feats.masked_fill((valide.sum(1) == 0).unsqueeze(-1), 0.0)

    def forward(self, inputs):
        batch_dict, item_dict, mask = self.get_inputs(inputs)
        batch_size = mask.shape[0]
        emb_list = []
        if batch_dict:
            emb_list.append(self.embedding_layer(batch_dict, flatten_emb=True))
        raw = item_dict["item_emb_d128"]
        raw_emb = raw.float().view(batch_size, -1, raw.shape[-1])
        item_feat_emb = self.embedding_layer(item_dict, flatten_emb=True)
        item_feat_emb = item_feat_emb.view(batch_size, -1, self.item_info_dim)
        target_emb = item_feat_emb[:, -1, :]
        sequence_emb = item_feat_emb[:, 0:-1, :]
        sim_feats = self.similarity_features(raw_emb, mask) if self.use_similarity else None  # avant l'attention
        pooling_emb = self.attention_layers(target_emb, sequence_emb, mask)
        emb_list += [target_emb, pooling_emb]
        if self.use_similarity:
            emb_list.append(self.sim_layer(sim_feats))
        y_pred = self.dnn(torch.cat(emb_list, dim=-1))
        return {"y_pred": y_pred}

    # --- méthodes identiques au DIN officiel du challenge ---
    def get_inputs(self, inputs, feature_source=None):
        batch_dict, item_dict, mask = inputs
        X_dict = dict()
        for feature, value in batch_dict.items():
            if feature in self.feature_map.labels:
                continue
            feature_spec = self.feature_map.features[feature]
            if feature_spec["type"] == "meta":
                continue
            if feature_source and not_in_whitelist(feature_spec["source"], feature_source):
                continue
            X_dict[feature] = value.to(self.device)
        for item, value in item_dict.items():
            item_dict[item] = value.to(self.device)
        return X_dict, item_dict, mask.to(self.device)

    def get_labels(self, inputs):
        labels = self.feature_map.labels
        y = inputs[0][labels[0]].to(self.device)
        return y.float().view(-1, 1)

    def get_group_id(self, inputs):
        return inputs[0][self.feature_map.group_id]

    def train_step(self, batch_data):
        return_dict = self.forward(batch_data)
        y_true = self.get_labels(batch_data)
        loss = self.compute_loss(return_dict, y_true)
        loss = loss / self.accumulation_steps
        loss.backward()
        if (self._batch_index + 1) % self.accumulation_steps == 0:
            nn.utils.clip_grad_norm_(self.parameters(), self._max_gradient_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
        return loss
