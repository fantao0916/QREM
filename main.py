import os
import json
import torch
import numpy as np
from typing_extensions import runtime
from unicodedata import digit
import pickle
from config import ReConfig
from model import *
from data_loader import ReDataset, ReCollate
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup, AutoTokenizer
from torch.optim import AdamW
import time


class Trainer:
    def __init__(self,
                 output_dir=None,
                 model=None,
                 train_loader=None,
                 save_step=500,
                 dev_loader=None,
                 test_loader=None,
                 optimizer=None,
                 schedule=None,
                 epochs=1,
                 device="cpu",
                 id2label=None,
                 ratio=1,
                 enc="amp"):
        self.output_dir = output_dir
        self.model = model
        self.train_loader = train_loader
        self.dev_loader = dev_loader
        self.test_loader = test_loader
        self.epochs = epochs
        self.device = device
        self.optimizer = optimizer
        self.schedule = schedule
        self.id2label = id2label
        self.save_step = save_step
        self.total_step = len(self.train_loader) * self.epochs
        self.ratio = ratio
        self.enc = enc

    def train(self):
        global_step = 1
        f1_best = 0.0
        f1_dev = []
        runtimes = []

        for epoch in range(1, self.epochs + 1):
            s_time = time.time()
            for step, batch_data in enumerate(self.train_loader):
                self.model.train()
                for key, value in batch_data.items():
                    batch_data[key] = value.to(self.device)
                input_ids = batch_data["input_ids"]
                attention_mask = batch_data["attention_mask"]
                token_type_ids = batch_data["token_type_ids"]
                labels = batch_data["labels"]
                output = self.model(input_ids, attention_mask, token_type_ids, labels)
                loss = output.loss
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.schedule.step()
                print(f"【train】{epoch}/{self.epochs} {global_step}/{self.total_step} loss:{loss.item()}")
                global_step += 1
                #if global_step % self.save_step == 0:
                 #   torch.save(self.model.state_dict(), os.path.join(self.output_dir, "pytorch_model_ner.bin"))
            e_time = time.time()

            runtime_single = e_time - s_time
            runtimes.append(runtime_single)
            print(f"============Runtime: {runtime_single:.3f} s=================")
            f1 = self.dev()
            f1_dev.append(f1)
            print(f1)
            if f1 > f1_best:
                f1_best = f1
                print(f"******f1_best: {f1_best}******")

                p = os.path.join(self.output_dir, self.model.name+"-"+str(self.ratio)+self.enc+"/")
                if not os.path.exists(p):
                    os.makedirs(p)
                torch.save(self.model.state_dict(), os.path.join(p, "pytorch_model_ner.bin"))
                print("****** SAVE ******")

        print(f">>>>>>>>>>>>AVG Runtime: {np.mean(runtimes):.3f} s<<<<<<<<<<<<<<<<")

        return f1_dev


    def dev(self):
        self.model.eval()
        preds = []
        trues = []
        for step, batch_data in enumerate(tqdm(self.dev_loader)):
            for key, value in batch_data.items():
                batch_data[key] = value.to(self.device)
            input_ids = batch_data["input_ids"]
            attention_mask = batch_data["attention_mask"]
            token_type_ids = batch_data["token_type_ids"]
            labels = batch_data["labels"]
            output = self.model(input_ids, attention_mask, token_type_ids, labels)
            logits = output.logits
            logits = logits.detach().cpu().numpy()
            logits = np.argmax(logits, -1)
            labels = labels.detach().cpu().numpy()

            preds.extend(logits)
            trues.extend(labels)
        report = classification_report(trues, preds, digits=4, output_dict=True,
                                       target_names=self.id2label.values())
        report_ = classification_report(trues, preds, digits=4,
                                        target_names=self.id2label.values())
        print(report_)
        f1 = report["macro avg"]["f1-score"]
        return f1


    def test(self):
        p = os.path.join(self.output_dir, self.model.name+"-"+str(self.ratio)+self.enc+"/")
        self.model.load_state_dict(torch.load(os.path.join(p, "pytorch_model_ner.bin")))
        self.model.eval()
        preds = []
        trues = []
        for step, batch_data in enumerate(tqdm(self.test_loader)):
            for key, value in batch_data.items():
                batch_data[key] = value.to(self.device)
            input_ids = batch_data["input_ids"]
            attention_mask = batch_data["attention_mask"]
            token_type_ids = batch_data["token_type_ids"]
            labels = batch_data["labels"]
            output = self.model(input_ids, attention_mask, token_type_ids, labels)
            logits = output.logits
            logits = logits.detach().cpu().numpy()
            logits = np.argmax(logits, -1)
            labels = labels.detach().cpu().numpy()

            preds.extend(logits)
            trues.extend(labels)

        report = classification_report(trues, preds, digits=4,
                                       target_names=self.id2label.values())
        report_ = classification_report(trues, preds, digits=4,
                                        target_names=self.id2label.values(), output_dict=True)

        return report, report_


def build_optimizer_and_scheduler(args, model, t_total):
    module = (
        model.module if hasattr(model, "module") else model
    )

    # 差分学习率
    no_decay = ["bias", "LayerNorm.weight"]
    model_param = list(module.named_parameters())

    bert_param_optimizer = []
    other_param_optimizer = []

    for name, para in model_param:
        space = name.split('.')
        # print(name)
        if space[0] == 'bert_module' or space[0] == "bert":
            #para.requires_grad = False
            bert_param_optimizer.append((name, para))
        else:
            other_param_optimizer.append((name, para))

    optimizer_grouped_parameters = [
        # bert other module
        {"params": [p for n, p in bert_param_optimizer if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay, 'lr': args.bert_learning_rate},
        {"params": [p for n, p in bert_param_optimizer if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0, 'lr': args.bert_learning_rate},

        # 其他模块，差分学习率
        {"params": [p for n, p in other_param_optimizer if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay, 'lr': args.crf_learning_rate},
        {"params": [p for n, p in other_param_optimizer if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0, 'lr': args.crf_learning_rate},
    ]

    #optimizer = torch.optim.Adam(optimizer_grouped_parameters, lr=0.001)
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.bert_learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(optimizer,
                                                num_warmup_steps=int(args.warmup_proportion * t_total),
                                                num_training_steps=t_total)

    return optimizer, scheduler


def read_pickle(path):
    with open(path, 'rb')as f:
        feats = pickle.load(f)
    return feats

def save_pickle(path, feats):
    with open(path, 'wb')as f:
        pickle.dump(feats, f)

def main(data_name, ratio):
    #args = NerConfig(data_name)
    print("layer", args.qlayers)
    tokenizer = AutoTokenizer.from_pretrained(args.bert_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if data_name == "chi":
        train_data = torch.load("guwen_data/chislec_rl/train_filter.pt")
        if ratio != 1:
            print(f"The proportion of training data is {ratio}")
            np.random.seed(42)
            dic = {i: [] for i in args.labels}
            for data in train_data:
                for l in args.labels:
                    if data["labels"][-1] == l:
                        dic[l].append(data)

            ratio_train_data = []
            for i in args.labels:
                ratio_data = np.random.choice(dic[i], int(len(dic[i]) * ratio))
                ratio_train_data.extend(ratio_data)

            train_data = ratio_train_data

        dev_data = torch.load("guwen_data/chislec_rl/valid_filter.pt")
        test_data = torch.load("guwen_data/chislec_rl/test_filter.pt")

    elif data_name == "clue":
        train_data = torch.load("guwen_data/clue_rl/train_filter.pt")
        if ratio != 1:
            print(f"The proportion of training data is {ratio}")
            np.random.seed(42)
            dic = {i: [] for i in args.labels}
            for data in train_data:
                for l in args.labels:
                    if data["labels"][-1] == l:
                        dic[l].append(data)

            ratio_train_data = []
            for i in args.labels:
                ratio_data = np.random.choice(dic[i], int(len(dic[i]) * ratio))
                ratio_train_data.extend(ratio_data)

            train_data = ratio_train_data

        dev_data = torch.load("guwen_data/clue_rl/valid_filter.pt")
        test_data = torch.load("guwen_data/clue_rl/test_filter.pt")

    train_dataset = ReDataset(train_data)
    dev_dataset = ReDataset(test_data)
    test_dataset = ReDataset(test_data)

    re_collate = ReCollate(args, tokenizer)
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=args.train_batch_size,
                              num_workers=2, collate_fn=re_collate.collate)
    dev_loader = DataLoader(dev_dataset, shuffle=False, batch_size=args.dev_batch_size,
                            num_workers=2, collate_fn=re_collate.collate)
    test_loader = DataLoader(test_dataset, shuffle=False, batch_size=args.dev_batch_size,
                             num_workers=2, collate_fn=re_collate.collate)

    model = Qnn_ResidualCon(args)

    print(f"****** {model.name} ******")

    model.to(device)
    t_toal = len(train_loader) * args.epochs
    optimizer, schedule = build_optimizer_and_scheduler(args, model, t_toal)

    train = Trainer(
        output_dir=args.output_dir,
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        schedule=schedule,
        epochs=args.epochs,
        device=device,
        id2label=args.id2label,
        ratio=args.ratio,
        enc=args.enc
    )

    f1_dev = train.train()
    report, report_dic = train.test()
    print("====== Performance in Testing set ====== \n")
    print(report)

    #return report_dic, f1_dev, model.name
    return report, f1_dev, model.name


if __name__ == "__main__":

    #data_name = "chi"
    data_name = "clue"
    args = ReConfig(data_name)

    if data_name == "chi":
        if len(args.qlayers) == 1:
            report_, f1_dev, model_name = main(data_name, ratio=args.ratio)
            save_pickle("res/" + data_name + "/" + model_name + ".pickle", f1_dev)
        else:
            for layer_num in args.qlayers:
                print(f"********** QLAYERS == {layer_num} **********")
                args.qlayers = layer_num
                report_, f1_dev, model_name = main(data_name, ratio=args.ratio)
                save_pickle("res/" + data_name + "/" + model_name + str(args.ratio) + args.enc + ".pickle", f1_dev)
                save_pickle("res/" + data_name + "/" + "dic_" + model_name + str(args.ratio) + args.enc + ".pickle", report_)

    elif data_name == "clue":
        if len(args.qlayers) == 1:
            report_, f1_dev, model_name = main(data_name, ratio=args.ratio)
            save_pickle("res/" + data_name + "/" + model_name + ".pickle", f1_dev)
        else:
            for layer_num in args.qlayers:
                print(f"********** QLAYERS == {layer_num} **********")
                args.qlayers = layer_num
                report_, f1_dev, model_name = main(data_name, ratio=args.ratio)
                save_pickle("res/" + data_name + "/" + model_name + str(args.ratio) + args.enc + ".pickle", f1_dev)
                save_pickle("res/" + data_name + "/" + "dic_" + model_name + str(args.ratio) + args.enc + ".pickle", report_)
