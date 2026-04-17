import torch
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from config import ReConfig
from transformers import AutoModel
from transformers import get_linear_schedule_with_warmup, AutoTokenizer


class ReDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]


class ReCollate:
    def __init__(self, args, tokenizer):
        self.tokenizer = tokenizer
        self.label2id = args.label2id
        self.max_seq_len = args.max_seq_len

    def collate(self, batch_data):
        batch_input_ids = []
        batch_attention_mask = []
        batch_token_type_ids = []
        batch_labels = []
        for d in batch_data:
            text = d["text"]
            labels = d["labels"]
            h = labels[0]
            t = labels[1]
            label = labels[2]
            # [CLS]text[SEP]h[SEP]t[SEP]
            pre_length = 4 + len(h) + len(t)
            if len(text) > self.max_seq_len - pre_length:
                text = text[:self.max_seq_len - pre_length]

            tmp_input_ids = self.tokenizer.tokenize("[CLS]" + h + "[SEP]" + t + "[SEP]" + text + "[SEP]")
            tmp_input_ids = self.tokenizer.convert_tokens_to_ids(tmp_input_ids)
            attention_mask = [1] * len(tmp_input_ids)
            input_ids = tmp_input_ids + [0] * (self.max_seq_len - len(tmp_input_ids))
            attention_mask = attention_mask + [0] * (self.max_seq_len - len(tmp_input_ids))
            token_type_ids = [0] * self.max_seq_len
            label = self.label2id[label]

            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_token_type_ids.append(token_type_ids)
            batch_labels.append(label)

        input_ids = torch.tensor(np.array(batch_input_ids))
        attention_mask = torch.tensor(np.array(batch_attention_mask))
        token_type_ids = torch.tensor(np.array(batch_token_type_ids))
        labels = torch.tensor(batch_labels)
        #labels = labels.type(torch.LongTensor)

        data = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "labels": labels,
        }
        return data

if __name__ == "__main__":
    data_name = "chi"
    args = ReConfig(data_name)
    tokenizer = AutoTokenizer.from_pretrained(args.bert_dir)

    train_data = torch.load("guwen_data/chis_rl/train.pt")
    train_dataset = ReDataset(train_data)
    re_collate = ReCollate(args, tokenizer)
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=20,
                              num_workers=2, collate_fn=re_collate.collate)
    for step, batch_data in enumerate(train_loader):
        print(len(batch_data["labels"]))
        print(batch_data["labels"])
