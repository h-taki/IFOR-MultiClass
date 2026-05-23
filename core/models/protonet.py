"""ProtoNet with cosine classifier for few-shot open-set recognition.

Core model used in the IFOR framework for prototype-based classification.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProtoNet(nn.Module):
    def __init__(self, backbone):
        super().__init__()

        # bias & scale of cosine classifier
        # Bias term used by the cosine-similarity classifier
        self.bias = nn.Parameter(torch.FloatTensor(1).fill_(0), requires_grad=True)
        # Scale term used by the cosine-similarity classifier
        self.scale_cls = nn.Parameter(torch.FloatTensor(1).fill_(10), requires_grad=True)

        # backbone
        self.backbone = backbone

    def cos_classifier(self, w, f):
        """
        w.shape = B, nC, d
        f.shape = B, M, d
        """
        f = F.normalize(f, p=2, dim=f.dim()-1, eps=1e-12)
        w = F.normalize(w, p=2, dim=w.dim()-1, eps=1e-12)

        cls_scores = f @ w.transpose(1, 2) # B, M, nC
        cls_scores = self.scale_cls * (cls_scores + self.bias)
        return cls_scores
    # Forward pass: process the support-set and query-set images
    def forward(self, supp_x, supp_y, x):
        # supp_x: support-set images, supp_y: corresponding labels, x: query-set images
        """
        supp_x.shape = [B, nSupp, C, H, W]
        supp_y.shape = [B, nSupp]
        x.shape = [B, nQry, C, H, W]
        """
        # Estimate the number of classes from the maximum label value in the support set;
        # +1 assumes labels are 0-indexed.
        num_classes = supp_y.max() + 1 # NOTE: assume B==1
        #
        B, nSupp, C, H, W = supp_x.shape
        # Extract features from the support-set images
        supp_f = self.backbone.forward(supp_x.view(-1, C, H, W))
        print("supp_f:",supp_f.size())
        # Merge all images in the batch back along the batch dimension
        supp_f = supp_f.view(B, nSupp, -1)
        # Convert labels into one-hot form and transpose to match the prototype computation
        supp_y_1hot = F.one_hot(supp_y, num_classes).transpose(1, 2) # B, nC, nSupp

        # B, nC, nSupp x B, nSupp, d = B, nC, d
        # Average per-class feature vectors to obtain the closed-prototype
        prototypes = torch.bmm(supp_y_1hot.float(), supp_f)
        print("prototype:", prototypes.size())
        # Normalize by the per-class support count to avoid division by zero
        prototypes = prototypes / supp_y_1hot.sum(dim=2, keepdim=True) # NOTE: may div 0 if some classes got 0 images
        print("prototype2:", prototypes.size())
        # Extract features from the query-set images
        feat = self.backbone.forward(x.view(-1, C, H, W))
        print("feat:",feat.size())
        feat = feat.view(B, x.shape[1], -1) # B, nQry, d
        print("feat:",feat.size())
        logits = self.cos_classifier(prototypes, feat) # B, nQry, nC
        return logits
