import torch
import torch.nn as nn
from config import ReConfig
from transformers import AutoModel
import pennylane as qml
import torch.nn.functional as F


class ModelOutput:
  def __init__(self, logits, labels, loss=None):
    self.logits = logits
    self.labels = labels
    self.loss = loss


class Qnn_ResidualCon(nn.Module):
  def __init__(self, args):
    super(Qnn_ResidualCon, self).__init__()
    self.bert = AutoModel.from_pretrained(args.bert_dir)
    self.qubits = args.qubits
    self.qlayers = args.qlayers
    self.args = args

    if args.enc == "amp":
      self.linear_trans = nn.Sequential(nn.Linear(768, 2 ** args.qubits), nn.ReLU())
      hidden_size = 2 ** args.qubits
    elif args.enc == "ang":
      self.linear_trans = nn.Sequential(nn.Linear(768, args.qubits), nn.ReLU())
      hidden_size = args.qubits

    self.max_seq_len = args.max_seq_len
    self.lm = nn.LayerNorm(args.qubits)
    self.qnn = self.ql()

    self.linear_act = nn.Sequential(nn.Linear(self.qubits+hidden_size, 128), nn.ReLU())
    self.linear_cls = nn.Sequential(nn.Linear(128, args.num_labels), nn.ReLU())
    self.name = f"qnnResidualCon_qubits={self.qubits}_qlayers={self.qlayers}"
    self.criterion = nn.CrossEntropyLoss()

  def forward(self, input_ids, attention_mask, token_type_ids, labels=None):
    bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                            token_type_ids=token_type_ids)
    seq_out = bert_output[1]  # [bs, 768]
    seq_out = self.linear_trans(seq_out) # [bs, self.qubits**2 / qubits]

    # qnn;
    q_seq_out = self.qnn(seq_out)
    q_seq_out = self.lm(q_seq_out)

    conca_seq_out = torch.cat((q_seq_out, seq_out), dim=-1)
    conca_seq_out = self.linear_act(conca_seq_out)
    conca_seq_out = self.linear_cls(conca_seq_out)

    loss = None
    if labels is not None:
      loss = self.criterion(conca_seq_out, labels)
    model_output = ModelOutput(conca_seq_out, labels, loss)

    return model_output

  def ql(self):
    dev = qml.device("default.qubit", wires=self.qubits)
    @qml.qnode(dev)
    def circuits(inputs, weights_0, weights_1):
      # 量子嵌入；
      if self.args.enc == "amp":
        qml.AmplitudeEmbedding(inputs, wires=range(self.qubits), normalize=True)
      elif self.args.enc == "ang":
        qml.AngleEmbedding(features=inputs, wires=range(self.qubits), rotation='Z')

      # Hadamard门，0 -> args.qubits;
      for idx, i in enumerate(range(self.qubits)):
        qml.Hadamard(wires=idx)
      # X门，0 -> args.qubits;
      for idx, i in enumerate(range(self.qubits)):
        qml.RX(weights_0[idx][0], wires=idx)
      # Y门，0 -> args.qubits;
      for idx, i in enumerate(range(self.qubits)):
        qml.RY(weights_0[idx][1], wires=idx)
      # Z门，0 -> args.qubits;
      for idx, i in enumerate(range(self.qubits)):
        qml.RZ(weights_0[idx][2], wires=idx)

      # 铺设量子神经网络；
      for layer in range(self.qlayers):

        if self.qubits == 2:
          qml.CNOT(wires=[0, 1])
          qml.CNOT(wires=[1, 0])

        else:
          # 量子纠缠; CNOT; step = 1
          for idx, i in enumerate(range(self.qubits)):
            if idx <= self.qubits - 2:
              qml.CNOT(wires=[idx, idx + 1])
            else:
              qml.CNOT(wires=[idx, 0])
          # 量子纠缠; CNOT; step = 2
          loc_0 = [i for i in range(self.qubits-2)] # [0, 1, 2, 3]
          loc_1 = [i+2 for i in loc_0] # [2, 3, 4, 5]
          for l_0, l_1 in zip(loc_0, loc_1):
            qml.CNOT(wires=[l_0, l_1])
          loc_0_rev, loc_1_rev = loc_0[::-1], loc_1[::-1] # [3, 2, 1, 0] [5, 4, 3, 2]
          for l_0, l_1 in zip(loc_0_rev, loc_1_rev):
            qml.CNOT(wires=[l_1, l_0])
          # 量子纠缠; CNOT; step = 3
          loc_0 = [i for i in range(self.qubits - 3)]  # [0, 1, 2]
          loc_1 = [i + 3 for i in loc_0]  # [3, 4, 5]
          for l_0, l_1 in zip(loc_0, loc_1):
            qml.CNOT(wires=[l_0, l_1])
          loc_0_rev, loc_1_rev = loc_0[::-1], loc_1[::-1]  # [2, 1, 0] [5, 4, 3]
          for l_0, l_1 in zip(loc_0_rev, loc_1_rev):
            qml.CNOT(wires=[l_1, l_0])

          if self.qubits > 4:
            # 量子纠缠; CNOT; step = 4
            loc_0 = [i for i in range(self.qubits - 4)]  # [0, 1]
            loc_1 = [i + 4 for i in loc_0]  # [4, 5]
            for l_0, l_1 in zip(loc_0, loc_1):
              qml.CNOT(wires=[l_0, l_1])
            loc_0_rev, loc_1_rev = loc_0[::-1], loc_1[::-1]  # [1, 0] [5, 4]
            for l_0, l_1 in zip(loc_0_rev, loc_1_rev):
              qml.CNOT(wires=[l_1, l_0])
            # 量子纠缠; CNOT; step = 5
            loc_0 = [i for i in range(self.qubits - 5)]  # [0, 1, 2]
            loc_1 = [i + 5 for i in loc_0]  # [5, 6, 7]
            for l_0, l_1 in zip(loc_0, loc_1):
              qml.CNOT(wires=[l_0, l_1])
            loc_0_rev, loc_1_rev = loc_0[::-1], loc_1[::-1]  # [2, 1, 0] [7, 6, 5]
            for l_0, l_1 in zip(loc_0_rev, loc_1_rev):
              qml.CNOT(wires=[l_1, l_0])

            if self.qubits > 6:
              # 量子纠缠; CNOT; step = 6
              loc_0 = [i for i in range(self.qubits - 6)]  # [0, 1]
              loc_1 = [i + 6 for i in loc_0]  # [6, 7]
              for l_0, l_1 in zip(loc_0, loc_1):
                qml.CNOT(wires=[l_0, l_1])
              loc_0_rev, loc_1_rev = loc_0[::-1], loc_1[::-1]  # [1, 0] [7, 6]
              for l_0, l_1 in zip(loc_0_rev, loc_1_rev):
                qml.CNOT(wires=[l_1, l_0])
              # 量子纠缠; CNOT; step = 7
              loc_0 = [i for i in range(self.qubits - 7)]  # [0]
              loc_1 = [i + 7 for i in loc_0]  # [7]
              for l_0, l_1 in zip(loc_0, loc_1):
                qml.CNOT(wires=[l_0, l_1])
              loc_0_rev, loc_1_rev = loc_0[::-1], loc_1[::-1]  # [0] [7]
              for l_0, l_1 in zip(loc_0_rev, loc_1_rev):
                qml.CNOT(wires=[l_1, l_0])

        # X门，0 -> args.qubits;
        for idx, i in enumerate(range(self.qubits)):
            qml.RX(weights_1[layer][idx][0], wires=idx)
        # Y门，0 -> args.qubits;
        for idx, i in enumerate(range(self.qubits)):
            qml.RY(weights_1[layer][idx][1], wires=idx)
        # Z门，0 -> args.qubits;
        for idx, i in enumerate(range(self.qubits)):
            qml.RZ(weights_1[layer][idx][2], wires=idx)

      # 进行量子测量；
      res = [qml.expval(qml.PauliZ(wires=i)) for i in range(self.qubits)]
      return res

    weight_shapes = {"weights_0": (self.qubits, 3), "weights_1": (self.qlayers, self.qubits, 3)}
    qnn = qml.qnn.TorchLayer(circuits, weight_shapes)
    weights_init_0 = nn.Parameter(torch.randn(self.qubits, 3), requires_grad=True)
    weights_init_1 = nn.Parameter(torch.randn(self.qlayers, self.qubits, 3), requires_grad=True)
    qnn.qnode_weights["weights_0"] = weights_init_0
    qnn.qnode_weights["weights_1"] = weights_init_1

    return qnn

