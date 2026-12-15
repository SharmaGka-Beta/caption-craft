import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def scaled_attention(Q, K, V, mask = None):

    d_k = Q.size(-1)

    scores = torch.matmul(Q, K.transpose(-2, -1))
    scores = scores / math.sqrt(d_k)

    if mask is not None:
        scores = scores.fill(mask == 0, float("-inf"))

    attention_weights = F.softmax(scores, dim = -1)

    output = torch.matmul(attention_weights, V)

    return output, attention_weights