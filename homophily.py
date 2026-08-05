import torch
from torch_geometric.datasets import WikipediaNetwork

dataset = WikipediaNetwork(
    root='./data',
    name='chameleon'
)

data = dataset[0]

edge_index = data.edge_index
labels = data.y

# source và target node của mỗi edge
src = edge_index[0]
dst = edge_index[1]

# kiểm tra label giống nhau
same_label = (labels[src] == labels[dst])

# homophily
homophily = same_label.float().mean()

print("Homophily:", homophily.item())