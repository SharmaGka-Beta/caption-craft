import torch
import torch.nn as nn
import torch.nn.functional as F


def add_conv(name, in_channels, out_channels, kernel_size, P, device, stride = 1):

    padding = kernel_size//2

    P[name] = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding).to(device)

def add_bn(name, channels, P, device):

    P[name] = nn.BatchNorm2d(channels).to(device)


def build_resnet(P, device):

    blocks = []
    inp = 16

    for g, (out, stride) in enumerate([(16, 1), (32, 2), (64, 2)], start=1):

        for b in range(3):
            blocks.append((
                f"g{g}b{b}",
                inp,
                out,
                stride if b == 0 else 1
            ))
            inp = out

    add_conv("stem", 3, 16, 3, P, device)
    add_bn("stem.bn", 16, P, device)

    for name, i, o, s in blocks:

        add_conv(name + ".c1", i, o, 3, P, device, stride=s)
        add_bn(name + ".bn1", o, P, device)

        add_conv(name + ".c2", o, o, 3, P, device)
        add_bn(name + ".bn2", o, P, device)

        if s != 1 or i != o:
            add_conv(name + ".sc", i, o, 1, P, device, stride=s)
            add_bn(name + ".scbn", o, P, device)

    P["visual_projection"] = torch.nn.Linear(64, 256).to(device)
    return blocks

def resnet_forward(P, blocks, x):

    x = F.relu(P["stem.bn"](P["stem"](x)))

    for name, i, o, s in blocks:

        identity = x

        out = F.relu(P[name + ".bn1"](P[name + ".c1"](x)))
        out = P[name + ".bn2"](P[name + ".c2"](out))

        if s != 1 or i != o:
            identity = P[name + ".scbn"](P[name + ".sc"](identity))

        x = F.relu(out + identity)

    return x


def visual_forward(P, blocks, x):

    x = resnet_forward(P, blocks, x)

    x = F.adaptive_avg_pool2d(x, (14, 14))
    x = x.flatten(2).transpose(1, 2)
    x = P["visual_projection"](x)

    return x