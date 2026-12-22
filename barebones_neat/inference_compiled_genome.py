
import math

class InferenceCompiledGenome:
    def __init__(self, conns, weights, biases, use_softmax, nodes):
        self.conns = conns              # lijst van tuples: (from_node, to_node)
        self.weights = weights          # dict: (from_node, to_node): weight
        self.biases = biases            # dict: node_id: bias_value
        self.use_softmax = use_softmax  # boolean
        self.nodes = nodes              # lijst van tuples: (node_id, "in"/"out"/"hidden")
        self.input_size = 0
        self.output_size = 0
        for node in nodes:
            if node[1] == "in":
                self.input_size += 1
            if node[1] == "out":
                self.output_size += 1
        self.conn_values = {}          # dict: (from_node, to_node): value

    def softmax(self, inputs):
        max_val = max(inputs)
        exp_waarden = [math.exp(x - max_val) for x in inputs]
        som_exp = sum(exp_waarden)
        return [geexp / som_exp for geexp in exp_waarden]

    def forward(self, inputs):
        input_node_ids = [node_id for node_id, node_type in self.nodes if node_type == "in"]
        output_node_ids = [node_id for node_id, node_type in self.nodes if node_type == "out"]
        hidden_node_ids = [node_id for node_id, node_type in self.nodes if node_type == "hidden"]

        all_nodes = set()
        for integer, layertype in self.nodes:
            all_nodes.add(integer)

        node_values = {node_id: 0.0 for node_id in all_nodes}

        self.conn_values = {}

        for i, node_id in enumerate(input_node_ids):
            node_values[node_id] = inputs[i]

        sorted_nodes = sorted(list(all_nodes))

        for _ in range(2):
            next_values = {node_id: 0.0 for node_id in all_nodes}

            for i, node_id in enumerate(input_node_ids):
                next_values[node_id] = inputs[i]

            for from_node, to_node in self.conns:
                signal = node_values[from_node] * self.weights[(from_node, to_node)]
                self.conn_values[(from_node, to_node)] = signal
                next_values[to_node] += signal

            for node_id in sorted_nodes:
                if node_id not in input_node_ids:
                    bias = self.biases.get(node_id, 0.0)
                    total_input = next_values[node_id] + bias

                    if self.use_softmax and node_id in output_node_ids:
                        node_values[node_id] = total_input
                    else:
                        node_values[node_id] = math.tanh(total_input)
                else:
                    node_values[node_id] = next_values[node_id]

        raw_outputs = [node_values[node_id] for node_id in output_node_ids]

        if self.use_softmax:
            return self.softmax(raw_outputs)
        else:
            return raw_outputs