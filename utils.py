
import numpy as np
import torch
import gensim.downloader as api
from transformers import AutoTokenizer, AutoModel

# Global variables for models to be loaded once
_glove_model = None
_bert_tokenizer = None
_bert_model = None

def load_models():
    """
    Load the GloVe and BERT models into global variables.
    This should be called at application startup.
    """
    global _glove_model, _bert_tokenizer, _bert_model
    
    # Load GloVe
    if _glove_model is None:
        print("Loading GloVe model...")
        _glove_model = api.load("glove-wiki-gigaword-100")
        print("GloVe model loaded.")

    # Load BERT
    if _bert_model is None:
        print("Loading BERT model...")
        model_name = "bert-base-uncased"
        _bert_tokenizer = AutoTokenizer.from_pretrained(model_name)
        _bert_model = AutoModel.from_pretrained(model_name)
        _bert_model.eval()
        print("BERT model loaded.")

def get_glove_embedding(sentence: str) -> np.ndarray:
    """
    Return a sentence embedding using GloVe.
    Strategy: average of word embeddings for tokens found in the GloVe vocab.
    Shape: (100,)
    """
    if _glove_model is None:
        load_models()
        
    tokens = sentence.lower().split()
    vectors = []

    for token in tokens:
        if token in _glove_model.key_to_index:
            vectors.append(_glove_model[token])

    if not vectors:
        return np.zeros(_glove_model.vector_size, dtype=np.float32)

    return np.mean(vectors, axis=0)

def get_bert_embedding(sentence: str) -> np.ndarray:
    """
    Return a sentence embedding using BERT.
    Strategy: mean pooling of the last hidden state.
    Shape: (768,)
    """
    if _bert_model is None:
        load_models()

    encoded = _bert_tokenizer(
        sentence,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = _bert_model(**encoded)

    last_hidden_state = outputs.last_hidden_state
    attention_mask = encoded["attention_mask"]

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_embeddings = last_hidden_state * mask
    summed = torch.sum(masked_embeddings, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    mean_pooled = summed / counts

    return mean_pooled.squeeze(0).cpu().numpy()

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    denom = (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    if denom == 0:
        return 0.0
    return float(np.dot(vec1, vec2) / denom)

def update_edge_weights_with_embeddings(graph: dict, embedding_type: str = 'bert') -> tuple[dict, dict]:
    """
    Updates edge weights in the graph based on cosine similarity of node text embeddings.
    
    Args:
        graph: Dictionary with 'nodes' and 'edges'.
        embedding_type: 'bert' or 'glove'.
    
    Returns:
        updated_graph, id_to_emb
    """
    if embedding_type.lower() == 'glove':
        get_embd = get_glove_embedding
    else:
        # Default to BERT
        get_embd = get_bert_embedding

    id_to_text = {node["id"]: node["text"] for node in graph["nodes"]}
    id_to_emb = {}

    def get_node_emb(node_id):
        if node_id not in id_to_emb:
            if node_id in id_to_text:
                text = id_to_text[node_id]
                id_to_emb[node_id] = np.asarray(get_embd(text))
            else:
                # Fallback if node has no text (should not happen based on requirements, but for safety)
                # Using BERT size as default fallback or generic zero
                size = 100 if embedding_type.lower() == 'glove' else 768
                id_to_emb[node_id] = np.zeros(size)
        return id_to_emb[node_id]

    # Update edge weights
    # We modify the graph in place, but let's return it as well
    for edge in graph["edges"]:
        src_id = edge["source"]
        tgt_id = edge["target"]

        src_emb = get_node_emb(src_id)
        tgt_emb = get_node_emb(tgt_id)

        edge["weight"] = cosine_similarity(src_emb, tgt_emb)

    return graph, id_to_emb

def build_adjacency_matrix(graph: dict) -> np.ndarray:
    num_nodes = len(graph["nodes"])
    # Ensure mapping from ID to index 0..N-1
    # Sort by ID to ensure deterministic order if needed, or just use order of appearance
    # The notebook used: id_to_index = {node["id"]: i for i, node in enumerate(graph["nodes"])}
    # We will stick to that.
    id_to_index = {node["id"]: i for i, node in enumerate(graph["nodes"])}
    
    A = np.zeros((num_nodes, num_nodes), dtype=float)

    for edge in graph["edges"]:
        if edge["source"] in id_to_index and edge["target"] in id_to_index:
            i = id_to_index[edge["source"]]
            j = id_to_index[edge["target"]]
            weight = edge.get("weight", 0.0)
            A[i, j] = weight
            A[j, i] = weight

    return A

def build_laplacian_matrix(A: np.ndarray) -> np.ndarray:
    D = np.diag(A.sum(axis=1))
    L = D - A
    return L

def calculate_adjacency_energy(graph: dict) -> float:
    # Build A directly from graph (weights might be pre-existing or 1.0 if not specified? 
    # Validating if weights are needed. The prompt implies input is just the graph. 
    # If weights are missing, we should probably treat them as unweighted or require them.
    # But usually energy implies weighted if defined by similarity.
    # The user instruction: "The input should be only the graph". 
    # If the user sends a graph WITHOUT weights, we can't calculate 'Adjacency Energy'
    # in the context of this notebook unless we generate them.
    # However, standard Adjacency Energy is just sum of eigenvalues of A.
    # I will assume the graph provided to this endpoint either has weights OR we generate them using BERT default?
    # No, usually "Energy of a Graph" (Gutman energy) is on the adjacency matrix of the structure.
    # But this notebook is specifically about "similarity of node metadata".
    # I will assume:
    # 1. If weights are present, use them.
    # 2. If weights are NOT present but text is, generate weights (using BERT default).
    # 3. If neither, assume weight 1.0 (structural).
    # actually, for consistency with the notebook which is all about embedding similarity, 
    # I should probably always update weights with embeddings if text is available.
    # Let's check the notebook flow again. The notebook explicitly does "update_edge_weights_with_embeddings" before all calculations except the first definition.
    # Wait, Cell 3 (Adjacency matrix) runs on `graph` (the dummy example).
    # Cell 3 example graph HAS weights (1.0).
    # Then `updated_graph` is created with embeddings.
    # So I will enforce: Generate weights if text is present. If not, use existing.
    
    # Actually, to make it clean, I will expose an endpoint that allows specifying the embedding model, or computing it.
    # But the user said "different endpoints for each type of energy calculation".
    # I'll implement a helper that ensures weights are ready.
    pass

def ensure_weights(graph: dict) -> tuple[dict, dict]:
    # Check if weights exist. If not, or if we want to force embedding usage...
    # The notebook flow implies we WANT embedding-based weights.
    # I'll update weights if 'text' is present in nodes.
    # If not, I'll rely on existing 'weight' or default to 1.
    
    has_text = any("text" in n for n in graph["nodes"])
    id_to_emb = {}
    
    if has_text:
        # Use BERT by default as it's the more 'advanced' one in the notebook
        graph, id_to_emb = update_edge_weights_with_embeddings(graph, embedding_type='bert')
    else:
        # Just ensure weights exist
        for edge in graph["edges"]:
            if "weight" not in edge:
                edge["weight"] = 1.0
        # If we need id_to_emb for Dirichlet/Quadratic but have no text...
        # We can't really compute those energies meaningfully without embeddings.
        # We will return empty dict for embeddings.
        pass
    
    return graph, id_to_emb

# ----------------- Energy Functions -----------------

def energy_adjacency(graph: dict) -> float:
    graph, _ = ensure_weights(graph)
    A = build_adjacency_matrix(graph)
    eigenvalues = np.linalg.eigvals(A)
    energy = float(np.sum(np.abs(eigenvalues)))
    return energy

def energy_laplacian(graph: dict) -> float:
    graph, _ = ensure_weights(graph)
    A = build_adjacency_matrix(graph)
    L = build_laplacian_matrix(A)
    lap_eigvals = np.linalg.eigvals(L)
    
    # Trace(L) = 2*m
    two_m = np.trace(L)
    n = A.shape[0]
    avg_degree = two_m / n if n > 0 else 0
    
    energy = float(np.sum(np.abs(lap_eigvals - avg_degree)))
    return energy

def energy_dirichlet(graph: dict) -> float:
    graph, id_to_emb = ensure_weights(graph)
    A = build_adjacency_matrix(graph)
    
    if not id_to_emb:
        # Cannot compute without embeddings
        return 0.0
        
    n = A.shape[0]
    # Reconstruct id_to_index to match A's order
    id_to_index = {node["id"]: i for i, node in enumerate(graph["nodes"])}
    
    # Stack embeddings in correct order matching A (index i corresponds to nodes[i])
    # id_to_emb keys are IDs.
    # We need embeddings for index 0, 1, ... N-1
    # The nodes list is the source of truth for index order.
    embeddings_list = []
    dim = len(next(iter(id_to_emb.values()))) if id_to_emb else 0
    
    for node in graph["nodes"]:
        node_id = node["id"]
        if node_id in id_to_emb:
            embeddings_list.append(id_to_emb[node_id])
        else:
            embeddings_list.append(np.zeros(dim))
            
    X = np.stack(embeddings_list, axis=0)

    # Calculation: 0.5 * sum( A_ij * ||xi - xj||^2 )
    # Optimised: Trace(X.T @ L @ X)? 
    # Wait, Dirichlet energy IS Trace(X.T @ L @ X).
    # The notebook calculates it with a double loop, then defines `quadratic_form_energy` as Trace(X.T @ L @ X).
    # Let's check if they are the same.
    # \sum_{i,j} A_{ij} ||x_i - x_j||^2 = 2 * x^T L x.
    # The notebook returns 0.5 * energy, so it returns x^T L x.
    # So Dirichlet Energy == Quadratic Form Energy in this context.
    # However, I will implement the loop version if that's what `dirichlet_energy` was, 
    # or just use the matrix form which is faster.
    # The notebook has `dirichlet_energy` function doing the loop.
    # And `quadratic_form_energy` doing the trace.
    # I'll implement `dirichlet_energy` using the matrix form for performance, as they are mathematically equivalent.
    
    L = build_laplacian_matrix(A)
    return float(np.trace(X.T @ L @ X))

def energy_quadratic(graph: dict) -> float:
    # Same as Dirichlet in this definition
    return energy_dirichlet(graph)

def energy_entropy(graph: dict, eps: float = 1e-12) -> float:
    graph, _ = ensure_weights(graph)
    A = build_adjacency_matrix(graph)
    L = build_laplacian_matrix(A)
    
    eigvals = np.linalg.eigvalsh(L)
    eigvals = eigvals[eigvals > eps]
    
    if len(eigvals) == 0:
        return 0.0
        
    p = eigvals / eigvals.sum()
    entropy = -np.sum(p * np.log(p))
    return float(entropy)
