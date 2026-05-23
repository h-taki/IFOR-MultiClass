"""Episodic meta-sampler for IFOR: constructs support/query sets per few-shot episode."""
import torch
import numpy as np


class MetaSampler_IFOR(torch.utils.data.sampler.Sampler):
    def __init__(self, dataset, opts_runtime, train=True):
        super(MetaSampler_IFOR, self).__init__(dataset)

        self.iterations = opts_runtime.iterations
        # 5
        self.n_way = opts_runtime.n_way
        # 1
        self.k_shot = opts_runtime.k_shot
        # 15
        self.m_query = opts_runtime.m_query
        # 75
        self.p_base = opts_runtime.p_base
        # 5
        self.open_cls = opts_runtime.open_cls
        # 1
        self.open_shot = opts_runtime.open_shot
        # 15
        self.open_sample = opts_runtime.open_sample
        # 1
        self.fold = opts_runtime.fold
        self.train = train
        # Per-class sample counts
        self.n_sample_list = dataset.n_sample_list
        # if train:
        if True:
            # Number of classes in the dataset (closed-set and open-set)
            # 11
            self.n_cls = dataset.cls_num
            self.base_cls = 0
            self.idx_list = []
            # Record, for each class in the dataset, the absolute index range of
            # the samples that belong to that class. For example, if
            # self.n_sample_list is [3, 5, 2], the first class owns 3 samples,
            # the second class owns the next 5 samples, and the third class
            # owns the final 2 samples.
            """
            self.idx_list is populated as follows:
                [0, 1, 2, ..., 99]        (class 0)
                [100, 101, 102, ..., 199] (class 1)
                [200, 201, 202, ..., 299] (class 2)
                    to be continued...
                [1000, 1001, 1002, ..., 1099] (class 10)
            """
            for i in range(self.n_cls):
                self.idx_list.append(np.arange(self.n_sample_list[:i].sum(), self.n_sample_list[:i+1].sum()))
        else:
            # Number of open-set classes (e.g., val categories: 16)
            self.n_cls = dataset.open_cls_num
            # Number of closed-set classes (e.g., train+val categories)
            self.base_cls = dataset.cls_num
            self.idx_list = []
            for i in range(dataset.cls_num):
                self.idx_list.append(np.arange(self.n_sample_list[:i].sum(), self.n_sample_list[:i+1].sum()))

    def __iter__(self):
        for it in range(self.iterations):
            batch_closed_s = torch.zeros(self.n_way * self.k_shot)
            batch_closed_q = torch.zeros(self.n_way * self.m_query)
            batch_open_s = torch.zeros(self.open_cls * self.open_shot)
            batch_open_q = torch.zeros(self.open_cls * self.open_sample)
            # Randomly permute the integer list 0..n_cls-1 (train: 28, test: 11)
            cls_all = torch.from_numpy(np.random.permutation(self.n_cls))
            # Choose n_way (5) classes for the FSL closed-set
            cls_fsl = cls_all[:self.n_way]
            # Choose open_cls (5) additional classes for OSR from the remainder
            cls_open = cls_all[self.n_way: self.n_way + self.open_cls]
            # Select the n_shot (1) samples for FSL; collect support and query and assemble the batch
            for c in range(self.n_way):
                # n_sample_list: number of samples per class
                # cls_fsl: list of the self.n_way classes randomly selected for FSL
                # Get the number of samples available for the current class via
                # .item() to obtain a built-in Python int
                # test(100)
                n_sample = int(self.n_sample_list[cls_fsl[c]+self.base_cls].item())
                # Randomize the per-class sample order;
                # 'samples' holds 16 (= k_shot 1 + m_query 15) selected sample indices
                samples = np.random.permutation(n_sample)[:self.k_shot + self.m_query]
                # Pick k_shot samples from the category as support
                supports = samples[:self.k_shot]
                # Use the rest as query samples
                querys = samples[self.k_shot:]
                # Store support- and query-set indices.
                # Adding self.n_sample_list[:cls_fsl[c]+self.base_cls].sum() converts the per-class
                # index into the absolute index inside the whole dataset.
                batch_closed_s[self.k_shot*c:self.k_shot*(c+1)] = torch.from_numpy(supports) + self.n_sample_list[:cls_fsl[c]+self.base_cls].sum()
                batch_closed_q[self.m_query*c:self.m_query*(c+1)] = torch.from_numpy(querys) + self.n_sample_list[:cls_fsl[c]+self.base_cls].sum()
            # Pick OSR samples
            # Repeat for each open-set class (5 classes)
            for c in range(self.open_cls):
                # Randomly pick self.open_sample (15) indices from each open-set class
                n_sample = int(self.n_sample_list[cls_open[c]+self.base_cls].item())
                samples = np.random.permutation(n_sample)[:self.open_shot + self.open_sample]
                # Pick k_shot support samples from the category
                supports = samples[:self.open_shot]
                # Use the rest as query samples
                querys = samples[self.open_shot:]
                batch_open_s[self.open_shot*c:self.open_shot*(c+1)] = torch.from_numpy(supports) + self.n_sample_list[:cls_open[c]+self.base_cls].sum()
                batch_open_q[self.open_sample*c:self.open_sample*(c+1)] = torch.from_numpy(querys) + self.n_sample_list[:cls_open[c]+self.base_cls].sum()
            # Concatenate idx_list into a 1-D array containing indices 0..(total samples - 1)
            idx_all = np.concatenate(self.idx_list)
            # Shuffle idx_all randomly
            np.random.shuffle(idx_all)

            # Training
            if self.train:
                # Take the first self.p_base (75) indices of idx_all
                batch_e = torch.from_numpy(idx_all[:self.p_base]).float()
                batch = torch.cat((batch_closed_s, batch_closed_q, batch_open_q, batch_e), dim=0).long().view(-1)
                yield batch
            # Evaluation
            else:
                if self.fold > 1:
                    fold_q = int(self.n_way * self.m_query / self.fold)
                    fold_open = int(self.open_cls * self.open_sample / self.fold)
                    for i in range(self.fold):
                        batch_closed_q_fold = batch_closed_q[fold_q*i:fold_q*(i+1)]
                        batch_open_q_fold = batch_open_q[fold_open*i:fold_open*(i+1)]
                        batch = torch.cat((batch_closed_s, batch_open_s, batch_closed_q_fold, batch_open_q_fold), dim=0).long().view(-1)
                        yield batch
                else:
                    batch = torch.cat((batch_closed_s, batch_open_s, batch_closed_q, batch_open_q), dim=0).long().view(-1)
                    yield batch

    def __len__(self):
        # Total number of yielded batches across all episodes
        return self.iterations * self.fold
