import os
import torch
import json

#from transformers import BertTokenizer


class CommonConfig:
    bert_dir = "bert_anc" #ethanyt/guwenbert-base
    output_dir = "./checkpoint/"
    data_dir = "./guwen_data/"


class ReConfig:
    def __init__(self, data_name):
        cf = CommonConfig()
        self.bert_dir = cf.bert_dir
        self.output_dir = cf.output_dir
        self.output_dir = os.path.join(self.output_dir, data_name)
        if not os.path.exists(self.output_dir):
            os.mkdir(self.output_dir)
        self.data_dir = cf.data_dir

        self.data_path = os.path.join(os.path.join(self.data_dir, data_name), "re_data")

        if data_name == "chi":

            self.labels = torch.load("guwen_data/chislec_rl/labs_filter.pt")

            print(self.labels)
            self.num_labels = len(self.labels)
            self.label2id = {label: i for i, label in enumerate(self.labels)}
            print(self.label2id)
            self.id2label = {i: label for i, label in enumerate(self.labels)}

        elif data_name == "clue":
            self.labels = torch.load("guwen_data/clue_rl/labs_filter.pt")

            print(self.labels)
            self.num_labels = len(self.labels)
            self.label2id = {label: i for i, label in enumerate(self.labels)}
            print(self.label2id)
            self.id2label = {i: label for i, label in enumerate(self.labels)}

        self.max_seq_len = 100
        self.epochs = 50
        self.train_batch_size = 32
        self.dev_batch_size = 32
        #self.learning_rate = 3e-5
        self.bert_learning_rate = 3e-5
        self.crf_learning_rate = 3e-5
        self.adam_epsilon = 1e-8
        self.weight_decay = 0.01
        self.warmup_proportion = 0.01
        self.save_step = 500
        self.ratio = 1

        # quantum parts;
        self.qubits = 8
        self.qlayers = [9]
        self.enc = "amp"


