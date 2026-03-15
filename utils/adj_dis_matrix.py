import csv
import numpy as np


def get_adj_dis_matrix(distance_file, num_nodes, direction=False, id_file=None):
    adjacency_matrix = np.zeros((int(num_nodes), int(num_nodes)), dtype=np.float32)
    distance_matrix = np.zeros((int(num_nodes), int(num_nodes)), dtype=np.float32)

    if id_file:
        with open(id_file, "r") as file:
            node_id_map = {
                int(node_id): mapped_index
                for mapped_index, node_id in enumerate(file.read().strip().split("\n"))
            }

        with open(distance_file, "r") as file:
            file.readline()
            reader = csv.reader(file)
            for row in reader:
                if len(row) != 3:
                    continue
                source_node, target_node, distance = int(row[0]), int(row[1]), float(row[2])
                adjacency_matrix[node_id_map[source_node], node_id_map[target_node]] = 1
                distance_matrix[node_id_map[source_node], node_id_map[target_node]] = distance
                if not direction:
                    adjacency_matrix[node_id_map[target_node], node_id_map[source_node]] = 1
                    distance_matrix[node_id_map[target_node], node_id_map[source_node]] = distance
        return adjacency_matrix, distance_matrix

    with open(distance_file, "r") as file:
        file.readline()
        reader = csv.reader(file)
        for row in reader:
            if len(row) != 3:
                continue


    return adjacency_matrix, distance_matrix


def get_Laplacian(adjacency_matrix):
    assert (adjacency_matrix - adjacency_matrix.transpose()).sum() == 0
    degree_matrix = np.diag(np.sum(adjacency_matrix, axis=1))
    laplacian_matrix = degree_matrix - adjacency_matrix
    return laplacian_matrix


def scaled_Laplacian(adjacency_matrix):
    assert adjacency_matrix.shape[0] == adjacency_matrix.shape[1]
    degree_matrix = np.diag(np.sum(adjacency_matrix, axis=1))
    laplacian_matrix = degree_matrix - adjacency_matrix
    lambda_max = eigs(laplacian_matrix, k=1, which="LR")[0].real
    return (2 * laplacian_matrix) / lambda_max - np.identity(adjacency_matrix.shape[0])


def sym_norm_Adj(adjacency_matrix):
    assert adjacency_matrix.shape[0] == adjacency_matrix.shape[1]

    num_nodes = adjacency_matrix.shape[0]
    adjacency_matrix = adjacency_matrix + np.identity(num_nodes)
    degree_matrix = np.diag(np.sum(adjacency_matrix, axis=1))
    normalized_adjacency = np.dot(np.sqrt(degree_matrix), adjacency_matrix)
    normalized_adjacency = np.dot(normalized_adjacency, np.sqrt(degree_matrix))

    return normalized_adjacency




def trans_norm_Adj(adjacency_matrix):
    assert adjacency_matrix.shape[0] == adjacency_matrix.shape[1]

    adjacency_matrix = adjacency_matrix.transpose()
    num_nodes = adjacency_matrix.shape[0]
    adjacency_matrix = adjacency_matrix + np.identity(num_nodes)
    degree_matrix = np.diag(1.0 / np.sum(adjacency_matrix, axis=1))
    normalized_adjacency = np.dot(degree_matrix, adjacency_matrix)

    return normalized_adjacency


if __name__ == "__main__":
    adjacency_matrix, distance_matrix = get_adj_dis_matrix(

    )
    print(distance_matrix)
    normalized_distance_matrix = norm_Adj(distance_matrix)
    print(normalized_distance_matrix)
    print(adjacency_matrix)