import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def scaled_attention(Q, K, V, mask = None):

    d_k = Q.size(-1)

    scores = torch.matmul(Q, K.transpose(-2, -1))
    scores = scores / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    attention_weights = F.softmax(scores, dim = -1)

    output = torch.matmul(attention_weights, V)

    return output, attention_weights

def build_attention(P, type, device, d_model = 256):

    P[f"{type}_WQ"] = nn.Linear(d_model, d_model).to(device)
    P[f"{type}_WK"] = nn.Linear(d_model, d_model).to(device)
    P[f"{type}_WV"] = nn.Linear(d_model, d_model).to(device)
    P[f"{type}_WO"] = nn.Linear(d_model, d_model).to(device)

def multi_head_attention(P, Q, K, V, type, heads = 4, mask = None):

    batch_size = Q.size(0)
    seq_len = Q.size(1)
    d_model = Q.size(-1)
    d_k = d_model // heads

    Q = P[f"{type}_WQ"](Q)
    K = P[f"{type}_WK"](K)
    V = P[f"{type}_WV"](V)

    Q = Q.view(batch_size, -1, heads, d_k).transpose(1, 2)
    K = K.view(batch_size, -1, heads, d_k).transpose(1, 2)
    V = V.view(batch_size, -1, heads, d_k).transpose(1, 2)

    output, weights = scaled_attention(Q, K, V, mask)

    output = output.transpose(1, 2).contiguous()
    output = output.view(batch_size, seq_len, d_model)

    output = P[f"{type}_WO"](output)

    return output, weights

def causal_mask(sequence_len, device):

    mask = torch.tril(torch.ones(sequence_len, sequence_len, device=device))
    return mask == 1


def build_feed_forward(P, device, d_model = 256, d_ff = 1024):

    P["ffn_linear1"] = nn.Linear(d_model, d_ff).to(device)
    P["ffn_linear2"] = nn.Linear(d_ff, d_model).to(device)

def feed_forward(x, P):

    x = P["ffn_linear1"](x)
    x = F.relu(x)
    x = P["ffn_linear2"](x)

    return x

def build_decoder_layer(P, type, device, d_model=256, d_ff=1024):

    build_attention(P, f"{type}_self_attention", device, d_model=d_model)
    build_attention(P, f"{type}_cross_attention", device, d_model=d_model)

    P[f"{type}_linear1"] = nn.Linear(d_model, d_ff).to(device)
    P[f"{type}_linear2"] = nn.Linear(d_ff, d_model).to(device)

    P[f"{type}_norm1"] = nn.LayerNorm(d_model).to(device)
    P[f"{type}_norm2"] = nn.LayerNorm(d_model).to(device)
    P[f"{type}_norm3"] = nn.LayerNorm(d_model).to(device)

    P[f"{type}_dropout"] = nn.Dropout(0.1).to(device)

def decoder_single_forward(x, P, type, visual_features, causal_mask):

    dropout = P[f"{type}_dropout"]

    attention_output, _ = multi_head_attention(P, x, x, x, f"{type}_self_attention", mask=causal_mask)
    x = P[f"{type}_norm1"](x + dropout(attention_output))

    attention_output, _ = multi_head_attention(P, x, visual_features, visual_features, f"{type}_cross_attention")
    x = P[f"{type}_norm2"](x + dropout(attention_output))

    ff = P[f"{type}_linear1"](x)
    ff = F.relu(ff)
    ff = dropout(ff)
    ff = P[f"{type}_linear2"](ff)
    x = P[f"{type}_norm3"](x + dropout(ff))

    return x

def decoder_forward(x, P, visual_features, num_layers = 2, mask = None):

    for i in range(num_layers):

        type = f"decoder{i+1}"
        x = decoder_single_forward(x, P, type, visual_features, mask)

    return x

def output_projections(P, device, d_model = 256, vocab_size = 10000):
    P["output_projections"] = nn.Linear(d_model, vocab_size).to(device)

def project_output(x, P):
    return P["output_projections"](x)