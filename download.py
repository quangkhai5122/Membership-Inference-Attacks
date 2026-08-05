from torch_geometric.datasets import WikipediaNetwork

dataset = WikipediaNetwork(
    root="./data",
    name="chameleon",
    geom_gcn_preprocess=True
)

data = dataset[0]

print(data)
print(data.x.shape)
print(data.edge_index.shape)
print(data.y.shape)