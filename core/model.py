"""OpenNet: main model class integrating a feature extractor with a cosine classifier for IFOR."""
import torch
from torch import nn
from torch.nn import functional as F

from core.feat import feat_extract, BasicBlock, conv1x1

class OpenNet(nn.Module):
    def __init__(self, opts, args):
        super(OpenNet, self).__init__()

        self.opts = opts
        self.args = args
        self.num_classes = opts.model.num_classes

        self._norm_layer = nn.BatchNorm2d

        # Additional code
        # bias & scale of cosine classifier
        self.bias = nn.Parameter(torch.FloatTensor(1).fill_(0), requires_grad=True)
        self.scale_cls = nn.Parameter(torch.FloatTensor(1).fill_(10), requires_grad=True)


        opts.logger('Building up models ...')
        # feature extractor
        # train.mode defaults to open_few
        if opts.train.mode == 'regular':
            self.feat_net, self.block_expansion = feat_extract(opts, structure=opts.model.structure, branch=False)
        elif opts.train.open_detect == 'center':
            # self.feat_net, self.block_expansion = feat_extract(structure=opts.model.structure, branch=False)
            self.feat_net, self.block_expansion = feat_extract(opts, args, structure=opts.model.structure)
        # This branch is selected by default
        else:
            # self.feat_net, self.block_expansion = feat_extract(structure=opts.model.structure, branch=True)
            self.feat_net, self.block_expansion = feat_extract(opts, args, structure=opts.model.structure)
                # When args.structure == 'vit'
                # When arguments are passed to feat_extract, it invokes feat.py/get_backbone internally
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.sm = nn.Softmax(dim=1)

        # Used to map features into logits for computing the classification loss
        self.fc = nn.Linear(384 * self.block_expansion, self.num_classes)

        if opts.train.mode == 'openfew':
            self.cel_all = nn.CrossEntropyLoss()
            block = BasicBlock
            # self.inplanes = 512 * self.block_expansion
            # self.layer_sigs_0 = self._make_layer(block, 512, 2, stride=1)
            # self.inplanes = 512 * block.expansion * 2
            # self.layer_sigs_1 = self._make_layer(block, 512, 2, stride=1)

            # Model selection
            # To add a new model, register it here
            # and also in feat.py
            if self.opts.train.aux:
                print("args.arch",args.arch)
                if self.opts.model.structure == "resnet":
                    self.fc = nn.Linear(512 * self.block_expansion, self.num_classes)
                elif self.opts.model.structure == "vit":
                    if args.arch == 'resnet18' or args.arch == 'resnet18-fractal-1k' or args.arch == "resnet18-fractal-imgnet":
                        self.fc = nn.Linear(512 * self.block_expansion, self.num_classes)
                        print("custom_resnet")
                    elif args.arch == 'clip_vit_base_patch16':
                        self.fc = nn.Linear(512 * self.block_expansion, self.num_classes)
                    elif args.arch == 'vit-fractal-1k' or args.arch == 'vit-fractal-custom15' or args.arch == "vit-origin" or args.arch == "deit_tiny_patch16":
                        self.fc = nn.Linear(192 * self.block_expansion, self.num_classes)
                        # self.fc = nn.Linear(192 * self.block_expansion, self.num_classes)
                    elif args.arch == "dino_base_patch16" or args.arch == 'vit_base_patch16_224_in21k':
                        self.fc = nn.Linear(768 * self.block_expansion, self.num_classes)
                    else:
                        self.fc = nn.Linear(384 * self.block_expansion, self.num_classes)
                        print("custom_vit")
                    

        elif opts.train.mode == 'openmany':
            self.cel_all = nn.CrossEntropyLoss()
            block = BasicBlock
            # self.inplanes = 512 * self.block_expansion
            # self.layer_sigs_0 = self._make_layer(block, 512, 2, stride=1)
            # self.inplanes = 512 * block.expansion * 2
            # self.layer_sigs_1 = self._make_layer(block, 512, 2, stride=1)

        elif opts.train.mode == 'regular':
            self.cel_all = nn.CrossEntropyLoss()
            # self.fc = nn.Linear(512 * self.block_expansion, self.num_classes)
        else:
            raise NameError('Unknown mode ({})!'.format(opts.train.mode))

    def forward(self, batch, opts_runtime, train=True):

        if self.opts.train.mode == 'openmany':
            return self.forward_openmany(batch, opts_runtime, train)
        if self.opts.train.mode == 'openfew':
            return self.forward_openfew(batch, opts_runtime, train)
        if self.opts.train.mode == 'regular':
            return self.forward_regular(batch, train)

    def forward_openfew(self, batch, opts_runtime, train=True):
        # print("batch[0]:", batch[0].size())
            # batch[0]: torch.Size([250, 3, 224, 224])
        # print("batch[1]:", batch[1].size())
            # batch[1]: torch.Size([250])
        """
        Training mode.
        print("batch[0]:", batch[0].size())
            # batch[0]: torch.Size([250, 3, 224, 224])
        print("batch[1]:", batch[1].size())
            # batch[1]: torch.Size([250])

        batch[0] contains 250 images partitioned across the batch:
            - Input channels: 3
            - Image size: 224 x 224
        batch[1] contains 250 class labels corresponding to the images in the batch.

        Evaluation mode.
        print("batch[0]:", batch[0].size())
            # batch[0]: torch.Size([55, 10, 3, 224, 224])
        print("batch[1]:", batch[1].size())
            # batch[1]: torch.Size([55])

        batch[0] contains 55 * 10 images partitioned across the batch:
            - Input channels: 3
            - Image size: 224 x 224
        batch[1] contains 55 class labels corresponding to the images in the batch.
        In wcs_infrared.py, T.TenCrop expands each input image into 10 crops,
        so 55 unique images are actually used (each yielding 10 augmented crops).
        """

        # Extract the input images (input) and ground-truth labels (target) from batch,
        # and move each to the device specified by self.opts.ctrl.device (CPU or GPU).
        # This transfers the data to the device on which computation will be performed.
        input, target = batch[0].to(self.opts.ctrl.device), batch[1].to(self.opts.ctrl.device)
        if len(input.size()) > 4:
            # Extract the trailing three dimensions of the input, which represent (c, h, w).
            c = input.size(-3)
            h = input.size(-2)
            w = input.size(-1)
            # Reshape to (arbitrary batch size, channels, height, width).
            # -1 lets the remaining dimension be inferred automatically from the others.
            input = input.view(-1, c, h, w)
        # print("input:", input.size())
        # print("target:", target)
        # 5
        n_way = opts_runtime.n_way
        # 1
        k_shot = opts_runtime.k_shot
        # 15
        m_query = opts_runtime.m_query
        # 5
        open_cls = opts_runtime.open_cls
        1
        open_shot = opts_runtime.open_shot
        # 15
        open_sample = opts_runtime.open_sample
        # 1
        aug_scale = opts_runtime.aug_scale
        # print('aug_scale1', aug_scale)
        # Number of data folds (splits)
        # 1
        fold = opts_runtime.fold

        # 5
        closed_s_amount = n_way * k_shot
        # 75
        closed_q_amount = int(n_way * m_query / fold)
        # 50
        open_s_amount = open_cls * open_shot
        # 75
        open_q_amount = int(open_cls * open_sample / fold)
        # 55
        support_amount = closed_s_amount + open_s_amount

        features = torch.zeros(self.num_classes, 192, device=self.opts.ctrl.device) # shape=(image_number*100,64)
        total_id = torch.zeros(self.num_classes, dtype=torch.int32, device=self.opts.ctrl.device) # group number of the image

        # FEATURE EXTRACTION
        # x_all holds all feature-extraction outputs
        # print('input', target)
        x_all = self.feat_net(input)
        if self.opts.train.open_detect == 'center':
            # Store the features
            x_mu = x_all
            # print('x_mu', x_mu.size())
            # x_all torch.Size([1550, 192])
            # Features: 1550 = {support-set(5) + query-set(75) + open-set(75)} * T.TenCrop(aug_scale; 10)
            # Feature dimension: 192
        else:
            # Store the features in x_mu
            x_mu = x_all[0]
            # print("x_mu", x_mu.size())
            # x_sigs (possibly the std-dev branch — TODO: verify)
            x_sigs = x_all[1]
            # print("x_sigs", x_sigs.size())

        # LOSS OR ACCURACY
        if train:
            # TRAIN
            # Remove duplicates (across support, query, and open sets)
            target_unique, target_fsl = self.get_unique_target(target[:closed_s_amount+closed_q_amount])
            # # [1,2,4,3,0]
            target_closed_s = target_fsl[:closed_s_amount]
            # # [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2,
            # # 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3,
            # # 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            # # 0, 0, 0]
            target_closed_q = target_fsl[closed_s_amount:closed_s_amount+closed_q_amount]
            # print("target_fsl:", target_fsl)
            # print("target_closed_s:", target_closed_s)
            # print("target_closed_q:", target_closed_q.size())
            if self.opts.model.structure == "resnet":
                support_mu = x_mu[:closed_s_amount, :, :, :]
                query_mu = x_mu[closed_s_amount:closed_s_amount+closed_q_amount+open_q_amount, :, :, :]
                batch_size, feat_size, feat_h, feat_w = query_mu.size()
                # Iterate over the 5 classes, collecting element indices
                idxs = torch.stack([(target_closed_s == i).nonzero().squeeze() for i in range(self.opts.fsl.n_way)])
                if len(idxs.size()) < 2:
                    idxs.unsqueeze_(1)
                # Compute the mean of the support features
                mu = support_mu[idxs, :, :, :].mean(dim=1)
                # print("mu:",mu.size())
                # print("query_mu_whitten1:",query_mu.size())
                # default center
                if self.opts.train.open_detect == 'center':
                    closed_s_mu_whitten = mu
                    query_mu_whitten = query_mu
                    # print("closed_s_mu_whitten:",closed_s_mu_whitten.size())
                    # print("query_mu_whitten1:",query_mu_whitten.size())
                else:
                    sigs = support_sigs[idxs, :, :, :].mean(dim=1)
                    closed_s_mu_whitten = torch.mul(mu, sigs)
                    query_mu_whitten = torch.mul(query_mu.unsqueeze(1), sigs.unsqueeze(0))
                # After operation: [5, 512, 1, 1]
                # The support features have been pooled down to 1x1.
                # print("mu_whitten1",closed_s_mu_whitten.size())
                # closed_s_mu_whitten = self.avgpool(closed_s_mu_whitten)
                # print("mu_whitten2",closed_s_mu_whitten.size())
                # print("closed_s_mu_whitten:",closed_s_mu_whitten.size())
                # [5, 512]
                # Reshape to the expected form.
                closed_s_mu_whitten = closed_s_mu_whitten.view(-1, feat_size)
                # print("mu_whitten3",closed_s_mu_whitten.size())
                # print("closed_s_mu_whitten:",closed_s_mu_whitten.size())
                # print("query_mu_whitten1.5:",query_mu_whitten.view(-1, feat_size, feat_h, feat_w).size())
                # print("query_mu_whitten1",query_mu_whitten.size())
                # query_mu_whitten = self.avgpool(query_mu_whitten.view(-1, feat_size, feat_h, feat_w))
                # print("query_mu_whitten2",query_mu_whitten.size())
                # print("query_mu_whitten2:",query_mu_whitten.size())
                query_mu_whitten = query_mu_whitten.view(batch_size, -1, feat_size)
                # print("query_mu_whitten3",query_mu_whitten.size())
            elif self.opts.model.structure == "vit":
                # closed_s_mu_whitten stores the support-set features
                closed_s_mu_whitten = x_all[:closed_s_amount :]
                # print("mu_whitten1",closed_s_mu_whitten.size())

                # Collect the support-set indices for each class
                idxs = torch.stack([(target_closed_s == i).nonzero().squeeze() for i in range(self.opts.fsl.n_way)])
                # print("idx:",idxs)
                if len(idxs.size()) < 2:
                    idxs.unsqueeze_(1)
                    # print("idx2:",idxs)
                # Compute the prototype for each class
                closed_s_mu_whitten = closed_s_mu_whitten[idxs, :].mean(dim=1)
                # print("mu_whitten2",closed_s_mu_whitten.size())

                # Store the query-set and open-set features
                query_mu_whitten = x_all[closed_s_amount:closed_s_amount+closed_q_amount+open_q_amount,:]
                # print("query_mu_whitten1",query_mu_whitten.size())

                batch_size, feat_size = query_mu_whitten.size()

            if self.args.distance == "euclidean":
                # Reshape the tensor to (batch_size, -1, feat_size)
                # -1 is inferred dynamically
                query_mu_whitten = query_mu_whitten.view(batch_size, -1, feat_size)
                # print("query_mu_whitten",query_mu_whitten.size())
                # print("mu_whitten2.5",closed_s_mu_whitten.unsqueeze(0).size())
                # (Tried passing the loss without negation -> no effect)
                dist_few = -torch.norm(query_mu_whitten - closed_s_mu_whitten.unsqueeze(0), p=2, dim=2)
                # dist_few = torch.norm(query_mu_whitten - closed_s_mu_whitten.unsqueeze(0), p=2, dim=2)
                # print("dist_few_size:",dist_few.size())
                # print("dist_few:",dist_few)
            elif self.args.distance == "cosine":
                query_mu_whitten = query_mu_whitten.view(-1, batch_size, feat_size)

                # dist_few holds the predicted probability for each class
                dist_few = self.cos_classifier(self.args, closed_s_mu_whitten.unsqueeze(0), query_mu_whitten)
                dist_few = dist_few.squeeze(0)
                # print("dist_few_size:",dist_few.size())
                # print("dist_few:",dist_few)

            # Changes start here
            # query_mu_whitten = query_mu_whitten.view(-1, batch_size, feat_size)

            # query_mu_whitten = query_mu_whitten.view(batch_size, -1, feat_size)
            # print("query_mu_whitten2",query_mu_whitten.size())


            # dist_few = self.cos_classifier(self.args, closed_s_mu_whitten.unsqueeze(0), query_mu_whitten)
            # dist_few = -torch.norm(query_mu_whitten - closed_s_mu_whitten.unsqueeze(0), p=2, dim=2)
            # Additional code
            # dist_few = dist_few.squeeze(0)

            ## FSL loss
            # Keep only the query-set distances
            dist_few_few = dist_few[:closed_q_amount, :]
            # print("dist_few_few",dist_few_few)
            # Cross-entropy loss (cel_all)
            # Compares the query-set predictions against the ground-truth labels
            l_few = self.cel_all(dist_few_few, target_closed_q)
            # openfew loss
            # Compute the entropy cost, which measures the confidence/uncertainty of the predictions.
            # default: true

            ## OSR loss
            if self.opts.train.entropy:
                # Distances for the open-set class samples
                dist_few_open = dist_few[closed_q_amount:closed_q_amount+open_q_amount, :]
                # Compute the softmax and log-softmax for each element.
                # This yields per-sample class-probability and log-probability distributions.
                # Take the element-wise product to obtain the per-sample, per-class entropy cost.
                loss_open = F.softmax(dist_few_open, dim=1) * F.log_softmax(dist_few_open, dim=1)
                # Sum along the columns (row-wise) to get the per-sample entropy cost.
                loss_open = loss_open.sum(dim=1)
                # Mean entropy cost
                l_open = loss_open.mean()
            # If unused, assign 0
            else:
                l_open = torch.tensor([0])
            ## Classification loss
            # default: true
            # Compute the auxiliary-task loss
            if self.opts.model.structure == "resnet":
                target_base = target[closed_s_amount+closed_q_amount+open_q_amount:]
                # Extract the sample features used as input to the auxiliary task and store in base_mu
                base_mu = x_mu[closed_s_amount+closed_q_amount+open_q_amount:, :, :, :]
                if self.opts.train.aux:
                    # print("base_mu1",base_mu.size())
                    # Apply average pooling to compute the mean of the features
                    dist_base = self.avgpool(base_mu)
                    # print("dist_base1",dist_base.size())
                    # Reshape the tensor
                    dist_base = dist_base.view(-1, feat_size)
                    # print("dist_base2",dist_base.size())

                    # Use the fully-connected layer self.fc to produce auxiliary-task predictions.
                    cls_pred = self.fc(dist_base)
                    # print("cls_pred",cls_pred.size())
                    # print("target_base",target_base)
                    # Use set() to deduplicate and keep only unique elements
                    unique_numbers = set(target_base.tolist())

                    # Number of unique elements
                    unique_count = len(unique_numbers)
                    # 44
                    # print(unique_count)
                    # Use the cross-entropy loss (cel_all) to compute the auxiliary loss l_aux
                    l_aux = self.cel_all(cls_pred, target_base)
                else:
                    l_aux = torch.tensor([0])
            elif self.opts.model.structure == "vit":
                target_base = target[closed_s_amount+closed_q_amount+open_q_amount:]
                # Extract the sample features used as input to the auxiliary task and store in base_mu
                # The auxiliary task uses the support-set, query-set, and open-set to solve a
                # classification problem in order to obtain a classification loss.
                # Effectively serves as dist_base.
                base_mu = x_mu[closed_s_amount+closed_q_amount+open_q_amount:,:]
                # print("base_mu1",base_mu.size())
                base_size, feat_size = base_mu.size()
                # print("base_mu",base_mu.size())
                # print("base_mu", base_mu)
                if self.opts.train.aux:
                    # Use the fully-connected layer self.fc to produce auxiliary-task predictions.
                    # Extract features with ViT, then classify via the fully-connected layer.
                    cls_pred = self.fc(base_mu)
                    # print("cls_pred",cls_pred.size())

                    # Use the cross-entropy loss (cel_all) to compute the auxiliary loss l_aux
                    l_aux = self.cel_all(cls_pred, target_base)
                else:
                    l_aux = torch.tensor([0])
            if self.opts.train.entropy and self.opts.train.aux:
                loss = l_few + l_open * self.opts.train.loss_scale_entropy + l_aux * self.opts.train.loss_scale_aux
                log_loss = {'l_few': l_few, f'l_open({self.opts.train.loss_scale_entropy})': l_open * self.opts.train.loss_scale_entropy, 'raw_open': l_open, f'l_aux({self.opts.train.loss_scale_aux})': l_aux * self.opts.train.loss_scale_aux, 'raw_aux': l_aux}
            elif self.opts.train.entropy:
                loss = l_few + l_open * self.opts.train.loss_scale_entropy
                log_loss = {'l_few': l_few, f'l_open({self.opts.train.loss_scale_entropy})': l_open * self.opts.train.loss_scale_entropy, 'l_open': l_open}
            elif self.opts.train.aux:
                loss = l_few + l_aux * self.opts.train.loss_scale_aux
                log_loss = {'l_few': l_few, f'l_aux({self.opts.train.loss_scale_aux})': l_aux * self.opts.train.loss_scale_aux, 'raw_aux': l_aux}
            else:
                loss = l_few
                log_loss = {'l_few': l_few}

            return loss, base_mu, log_loss

        else:
            # TEST
            # Reassign labels into the contiguous range [0, num_unique_categories).
            # e.g. [9, 3, 4, 5, 7] => [4, 0, 1, 2, 3]
            # target_fsl_unique: holds the original (pre-conversion) labels
            # target_fsl: holds the converted labels
            target_closed = torch.cat((target[:closed_s_amount], target[support_amount:support_amount+closed_q_amount]), dim=0)
            print('target_closed_s', target[:closed_s_amount])
            target_fsl_unique, target_fsl = self.get_unique_target(target_closed)
            print('target_fsl_unique', target_fsl_unique)
            # Ground truth for the closed-support set
            target_closed_s = target_fsl[:closed_s_amount]
            print('target_closed_s', target_closed_s)
            # Ground truth for the closed-query set
            target_closed_q = target_fsl[closed_s_amount:closed_s_amount+closed_q_amount]
            # print('target_closed_q', target_closed_q)
            # print('target_fsl_unique', target_fsl_unique)

            target_open = torch.cat((target[closed_s_amount:support_amount], target[support_amount+closed_q_amount:]), dim=0)
            target_osr_unique, target_osr = self.get_unique_target(target_open)
            print('target_osr_unique', target_osr_unique)
            target_osr = target_osr + n_way
            target_open_s = target_osr[:open_s_amount]
            print('target_open_s', target_open_s)
            target_open_q = target_osr[open_s_amount:open_s_amount+open_q_amount]

            # target_unique, target_trans = self.get_unique_target(target)
            # target_closed_s = target_trans[:closed_s_amount]
            # print('target_closed_s', target_closed_s)
            # target_closed_q = target_trans[support_amount:support_amount+closed_q_amount]
            # target_open_s = target_trans[closed_s_amount:support_amount]
            # print('target_open_s', target_open_s)
            # target_open_q = target_trans[support_amount:support_amount+closed_q_amount+open_q_amount]

            if self.opts.model.structure == "resnet":
                support_mu = x_mu[:closed_s_amount*aug_scale, :, :, :]
                query_mu = x_mu[closed_s_amount*aug_scale:(closed_s_amount+closed_q_amount+open_q_amount)*aug_scale, :, :, :]
                # print("support_mu1:",support_mu.size())
                # print("query_mu1:",query_mu.size())
                batch_size, feat_size, feat_h, feat_w = query_mu.size()

                # fewshot
                # print("support_mu1.5:",support_mu.view(-1, aug_scale, feat_size, feat_h, feat_w).size())
                support_mu = support_mu.view(-1, aug_scale, feat_size, feat_h, feat_w).mean(dim=1)
                # print("support_mu2:",support_mu.size())

                if self.opts.train.open_detect == 'gauss':
                    support_sigs = support_sigs.view(-1, aug_scale, feat_size, feat_h, feat_w).mean(dim=1)
                idxs = torch.stack([(target_closed_s == i).nonzero().squeeze() for i in range(n_way)])
                # print("idx:",idxs)
                if len(idxs.size()) < 2:
                    idxs.unsqueeze_(1)
                    # print("idx2:",idxs)
                mu = support_mu[idxs, :, :, :].mean(dim=1)
                # print("mu:",mu.size())
                if self.opts.train.open_detect == 'center':
                    closed_s_mu_whitten = mu
                    query_mu_whitten = query_mu
                else:
                    sigs = support_sigs[idxs, :, :, :].mean(dim=1)
                    closed_s_mu_whitten = torch.mul(mu, sigs)
                    query_mu_whitten = torch.mul(query_mu.unsqueeze(1), sigs.unsqueeze(0))
                # print("aug_scale:",aug_scale)
                # print("mu_whitten1:",closed_s_mu_whitten.size())
                # closed_s_mu_whitten = self.avgpool(closed_s_mu_whitten)
                # print("mu_whitten2:",closed_s_mu_whitten.size())
                closed_s_mu_whitten = closed_s_mu_whitten.view(-1, feat_size)
                # print("mu_whitten3:",closed_s_mu_whitten.size())

                # print("query_mu_whitten1:",query_mu_whitten.size())
                # print("query_mu_whitten1.5:",query_mu_whitten.view(-1, feat_size, feat_h, feat_w).size())
                # query_mu_whitten = self.avgpool(query_mu_whitten.view(-1, feat_size, feat_h, feat_w))
                # print("query_mu_whitten2:",query_mu_whitten.size())
                query_mu_whitten = query_mu_whitten.view(batch_size, -1, feat_size)
                # print("query_mu_whitten3:",query_mu_whitten.size())
            elif self.opts.model.structure == "vit":
            # prepare class gauss
            # support_mu = x_mu[:closed_s_amount*aug_scale, :, :, :]
            # query_mu = x_mu[closed_s_amount*aug_scale:(closed_s_amount+closed_q_amount+open_q_amount)*aug_scale, :, :, :]
            # if self.opts.train.open_detect == 'gauss':
            #     support_sigs_0 = x_sigs[:closed_s_amount*aug_scale, :, :, :]
            #     support_sigs_1 = self.layer_sigs_0(support_sigs_0).mean(dim=0, keepdim=True).expand_as(support_sigs_0)
            #     support_sigs_1 = torch.cat((support_sigs_0, support_sigs_1), dim=1)
            #     support_sigs = self.layer_sigs_1(support_sigs_1)
            
            # batch_size, feat_size, feat_h, feat_w = query_mu.size()

            ## Store the features for each set
                # query_mu_whitten: holds the feature-extraction output for the closed-query set and the open-query set
                query_mu_whitten = x_all[support_amount*aug_scale:(support_amount+closed_q_amount+open_q_amount)*aug_scale,:]
                # print("query_mu_whitten1:",query_mu_whitten.size())
                # output>> query_mu_whitten1: torch.Size([1500, 192])
                # batch size: 1500 (closed-query set: 75*10, open-query set: 75*10)
                # Feature dimension: 192
                batch_size, feat_size = query_mu_whitten.size()
                # print('aug_scale2', aug_scale)

                ## Extract features for the closed-query set
                closed_q_mu_whitten = x_all[support_amount*aug_scale:(support_amount+closed_q_amount)*aug_scale, :]
                closed_q_mu_whitten = closed_q_mu_whitten.view(-1,aug_scale, feat_size).mean(dim=1)
                # print('closed_q_mu_whitten', closed_q_mu_whitten.size())
                # output>> closed_q_mu_whitten torch.Size([75, 192])

                ## Extract features for the open-query set
                open_q_mu_whitten = x_all[(support_amount+closed_q_amount)*aug_scale: , :]
                # print('open_q_mu_whitten1', open_q_mu_whitten.size())
                # output>> open_q_mu_whitten1 torch.Size([750, 192])
                open_q_mu_whitten = open_q_mu_whitten.view(-1,aug_scale, feat_size).mean(dim=1)
                # print('open_q_mu_whitten2', open_q_mu_whitten.size())
                # output>> open_q_mu_whitten2 torch.Size([75, 192])
                # print('open_q_mu_whitten2', open_q_mu_whitten)

                ## Extract features for the closed-support set
                # Collapse the crops produced by T.TenCrop( ) back into a single feature.
                # Average across the crops so each image is represented by one feature vector.
                # 5*10 => 5
                closed_s_mu_whitten = x_all[:closed_s_amount*aug_scale, :]
                # print("closed_s_mu_whitten1:",closed_s_mu_whitten.size())
                # output>> closed_s_mu_whitten1: torch.Size([50, 192])
                # print("closed_s_mu_whitten1.5:", closed_s_mu_whitten.view(-1,aug_scale, feat_size).size())
                # output>> closed_s_mu_whitten1.5: torch.Size([5, 10, 192])
                closed_s_mu_whitten = closed_s_mu_whitten.view(-1,aug_scale, feat_size).mean(dim=1)
                # print("closed_s_mu_whitten2:", closed_s_mu_whitten.size())
                # Combined one-liner equivalent to the two lines above
                # closed_s_mu_whitten = x_all[:closed_s_amount*aug_scale, :].view(-1,aug_scale, feat_size).mean(dim=1)

                ## Extract features for the open-support set
                open_s_mu_whitten = x_all[closed_s_amount*aug_scale:support_amount*aug_scale, :]
                # print("open_s_mu_whitten1:", open_s_mu_whitten.size())
                # output>> open_s_mu_whitten1: torch.Size([500, 192])
                open_s_mu_whitten = open_s_mu_whitten.view(-1,aug_scale, feat_size).mean(dim=1)
                # print("open_s_mu_whitten2:", open_s_mu_whitten.size())
                # output>> open_s_mu_whitten2: torch.Size([50, 192])

            ## Build the prototypes
                ## closed-support set
                # Collect the support-set indices belonging to each class
                idxs = torch.stack([(target_closed_s == i).nonzero().squeeze() for i in range(n_way)])
                print("closed_idx:",idxs)
                # output>> closed_idx: tensor([2, 0, 4, 1, 3], device='cuda:0')
                # When the indices are 1-D, add a dimension
                if len(idxs.size()) < 2:
                    # Add a dimension
                    idxs.unsqueeze_(1)
                    # print("idx2:",idxs)
                    """
                    idx2: tensor([[2],
                    [0],
                    [4],
                    [1],
                    [3]], device='cuda:0')
                    """
                # Average the features per class to obtain the prototype (class representative)
                # The prototypes are also sorted according to the magnitude of the input labels,
                # so dim 0 of closed_prototype is indexed by class label.
                closed_prototype = closed_s_mu_whitten[idxs, :].mean(dim=1)
                # print("closed_prototype:", closed_prototype.size())
                # output>> closed_prototype: torch.Size([5, 192])

                ## open-support set
                idxs = torch.stack([(target_open_s == i).nonzero().squeeze() for i in range(n_way, n_way+open_cls)])
                print("open_idx:",idxs)
                if len(idxs.size()) < 2:
                    idxs.unsqueeze_(1)
                open_prototype = open_s_mu_whitten[idxs, :].mean(dim=1)
                # print("open_prototype:", open_prototype.size())
                # output>> open_prototype: torch.Size([5, 192])

                ## Concatenate closed_prototype and open_prototype
                prototype = torch.cat((closed_prototype, open_prototype), dim=0)
                # print('prototype:', prototype.size())
                # prototype: torch.Size([10, 192])
                # Along dim 0, [0:5] is the closed-prototype and [5:10] is the open-prototype

            if self.args.distance == "euclidean":
                query_mu_whitten = query_mu_whitten.view(batch_size, -1, feat_size)
                # print("query_mu_whitten2:",query_mu_whitten.size())
                # output>> query_mu_whitten2: torch.Size([1500, 1, 192])
                # Compute the distance
                # print('prototype.unsqueeze(0):', prototype.unsqueeze(0).size)
                # output>> prototype.unsqueeze(0): torch.Size([1, 10, 192])
                # dist_few: stores the computed Euclidean distances
                dist_few = torch.norm(query_mu_whitten - prototype.unsqueeze(0), p=2, dim=2)
                # print('dist_few1:', dist_few.size())
                # output>> dist_few1: torch.Size([1500, 10])
                # 150*10 => 150(query-set; 75. open-set: 75)

            elif self.args.distance == "cosine":
                query_mu_whitten = query_mu_whitten.view(-1, batch_size, feat_size)
                dist_few = self.cos_classifier(self.args, closed_s_mu_whitten.unsqueeze(0), query_mu_whitten)
                dist_few = dist_few.squeeze(0)

            # Average the distances across the aug_scale crops produced by T.TenCrop()
            dist_few = dist_few.view(-1, aug_scale, n_way+open_cls).mean(dim=1)
            # print('dist_few2:', dist_few.size())
            # output>> dist_few2: torch.Size([150, 10])

            # Apply softmax to the per-query distances to obtain class probabilities
            dist_few_sm = self.sm(dist_few)
            # print("dist_few_sm",dist_few_sm.size())
            # dist_few_sm torch.Size([150, 10])
            # print("dist_few_sm",dist_few_sm)
            # Store predicted probabilities and predicted labels in all_score and all_pred
            if self.args.distance == "euclidean":
                all_score, all_pred = dist_few_sm.min(dim=1)
            elif self.args.distance == "cosine":
                all_score, all_pred = dist_few_sm.max(dim=1)
            # print("all_score",all_score.size())
            # all_score torch.Size([150])
            # print("all_pred",all_pred.size())
            # all_pred torch.Size([150])
            print("all_pred",all_pred)

            # Extract the query-set-only predictions from all predictions
            closed_pred = all_pred[:closed_q_amount]
            # print('closed_pred', closed_pred)
            open_pred = all_pred[closed_q_amount:closed_q_amount+open_q_amount]
            # print('open_pred', open_pred)
            closed_q = torch.ones(closed_q_amount)
            # print("closed_few:",closed_few)
            open_q = -torch.ones(open_q_amount)
            # print("closed_open:",closed_open)
            # Ground truth indicating closed-set vs. open-set
            target_osr = torch.cat((closed_q, open_q), dim=0)
            return closed_pred.detach().cpu(), open_pred.detach().cpu(), all_pred.detach().cpu(), \
                   target_closed_q.detach().cpu(), target_open_q.detach().cpu(), all_score.detach().cpu(), \
                   target_fsl_unique.detach().cpu(), closed_q_mu_whitten.detach().cpu(), \
                   open_q_mu_whitten.detach().cpu(), target_osr, dist_few_sm.detach().cpu()

    def forward_regular(self, batch, train=True):
        input, target = batch[0].to(self.opts.ctrl.device), batch[1].to(self.opts.ctrl.device)

        if len(input.size()) > 4:
            # Extract the trailing three dimensions of the input, which represent (c, h, w).
            c = input.size(-3)
            h = input.size(-2)
            w = input.size(-1)
            # Reshape to (arbitrary batch size, channels, height, width).
            # -1 lets the remaining dimension be inferred automatically from the others.
            input = input.view(-1, c, h, w)
        # print("input:", input.size())
        # print("target:", target)
        # During testing, TenCrop() expands each image into 10 crops
        # 10
        # aug_scale = opts_runtime.aug_scale
        # print('aug_scale1', aug_scale)
        aug_scale = 10

        # FEATURE EXTRACTION
        # x_all holds all feature-extraction outputs
        x_all = self.feat_net(input)
        if self.opts.train.open_detect == 'center':
            # Store the features
            x_mu = x_all
            # print('x_mu', x_mu.size())
            # x_all torch.Size([1550, 192])
            # Features: 1550 = {support-set(5) + query-set(75) + open-set(75)} * T.TenCrop(aug_scale; 10)
            # Feature dimension: 192
        else:
            # Store the features in x_mu
            x_mu = x_all[0]
            # print("x_mu", x_mu.size())
            # x_sigs (possibly the std-dev branch — TODO: verify)
            x_sigs = x_all[1]
            # print("x_sigs", x_sigs.size())
        if train:
            print('train mode')
        else :
            # TEST
            if self.opts.model.structure == "resnet":
                support_mu = x_mu[:closed_s_amount*aug_scale, :, :, :]
                query_mu = x_mu[closed_s_amount*aug_scale:(closed_s_amount+closed_q_amount+open_q_amount)*aug_scale, :, :, :]
                # print("support_mu1:",support_mu.size())
                # print("query_mu1:",query_mu.size())
                batch_size, feat_size, feat_h, feat_w = query_mu.size()

                # fewshot
                # print("support_mu1.5:",support_mu.view(-1, aug_scale, feat_size, feat_h, feat_w).size())
                support_mu = support_mu.view(-1, aug_scale, feat_size, feat_h, feat_w).mean(dim=1)
                # print("support_mu2:",support_mu.size())

                if self.opts.train.open_detect == 'gauss':
                    support_sigs = support_sigs.view(-1, aug_scale, feat_size, feat_h, feat_w).mean(dim=1)
                idxs = torch.stack([(target_closed_s == i).nonzero().squeeze() for i in range(n_way)])
                # print("idx:",idxs)
                if len(idxs.size()) < 2:
                    idxs.unsqueeze_(1)
                    # print("idx2:",idxs)
                mu = support_mu[idxs, :, :, :].mean(dim=1)
                # print("mu:",mu.size())
                if self.opts.train.open_detect == 'center':
                    closed_s_mu_whitten = mu
                    query_mu_whitten = query_mu
                else:
                    sigs = support_sigs[idxs, :, :, :].mean(dim=1)
                    closed_s_mu_whitten = torch.mul(mu, sigs)
                    query_mu_whitten = torch.mul(query_mu.unsqueeze(1), sigs.unsqueeze(0))
                # print("aug_scale:",aug_scale)
                # print("mu_whitten1:",closed_s_mu_whitten.size())
                # closed_s_mu_whitten = self.avgpool(closed_s_mu_whitten)
                # print("mu_whitten2:",closed_s_mu_whitten.size())
                closed_s_mu_whitten = closed_s_mu_whitten.view(-1, feat_size)
                # print("mu_whitten3:",closed_s_mu_whitten.size())

                # print("query_mu_whitten1:",query_mu_whitten.size())
                # print("query_mu_whitten1.5:",query_mu_whitten.view(-1, feat_size, feat_h, feat_w).size())
                # query_mu_whitten = self.avgpool(query_mu_whitten.view(-1, feat_size, feat_h, feat_w))
                # print("query_mu_whitten2:",query_mu_whitten.size())
                query_mu_whitten = query_mu_whitten.view(batch_size, -1, feat_size)
                # print("query_mu_whitten3:",query_mu_whitten.size())
            elif self.opts.model.structure == "vit":
                
                batch_size, feat_size = x_all.size()
                x_all = x_all.view(-1,aug_scale, feat_size).mean(dim=1)
                print('feature', x_all)
                print('feature size', x_all.size())
                # x_all_sm = self.sm(x_all)

            return x_all.detach().cpu()

        """ # FEATURE EXTRACTION
        x = self.feat_net(input)
        x = self.avgpool(x)
        N = x.size(0)
        x = x.view(N, -1)
        print(x.size())

        # LOSS OR ACCURACY
        if train:
            cls_pred = self.fc(x)
            loss = self.cel_all(cls_pred, target)
            return loss
        else:
            # TEST
            cls_pred = self.fc(x)
            _, pred_cls = cls_pred.max(dim=1)
            correct = torch.eq(pred_cls, target)
            return correct.sum().item() """

    # Evaluate which class (represented by w) each data point in f is most similar to
    def cos_classifier(self, args, w, f):
        """
        w.shape = B, nC, d
        w: the learned per-class prototypes (representatives)
        f.shape = B, M, d
        f: feature vectors of the input images
        """
        f = F.normalize(f, p=2, dim=f.dim()-1, eps=1e-12)
        w = F.normalize(w, p=2, dim=w.dim()-1, eps=1e-12)
        # print("f",f.size()),
        # print("w",w.size()),
        # f torch.Size([1, 150, 384])
        # w torch.Size([5, 384])
        cls_scores = f @ w.transpose(1, 2) # B, M, nC
        cls_scores = self.scale_cls * (cls_scores + self.bias)
        return cls_scores

    # Remove duplicate labels
    def get_unique_target(self, target):
        # Get the set of unique (deduplicated) categories across support, query, and open sets
        unique_labels, target_transformation = target.unique(return_inverse=True)

        return unique_labels, target_transformation

    # # Build a block containing convolution and normalization layers within the neural network model
    # def _make_layer(self, block, planes, blocks, stride=1):
    #     # Normalization layer
    #     norm_layer = self._norm_layer
    #     # Pooling (downsample) layer
    #     downsample = None
    #     # Set a downsample layer when stride != 1 or the channel dimensions mismatch
    #     if stride != 1 or self.inplanes != planes * block.expansion:
    #         downsample = nn.Sequential(
    #             conv1x1(self.inplanes, planes * block.expansion, stride),
    #             norm_layer(planes * block.expansion),
    #         )

    #     layers = []
    #     layers.append(block(self.inplanes, planes, stride, downsample, norm_layer))
    #     self.inplanes = planes * block.expansion
    #     for _ in range(1, blocks):
    #         layers.append(block(self.inplanes, planes,
    #                             norm_layer=norm_layer))

    #     return nn.Sequential(*layers)