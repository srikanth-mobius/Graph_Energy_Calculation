# Graph Energy Calculation API

This project provides a FastAPI-based service to calculate various graph energies. It leverages node metadata (text) to generate embeddings (using BERT or GloVe) and computes edge weights based on cosine similarity, which are then used in spectral graph theory calculations.

## Table of Contents
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [API Endpoints & Energy Types](#api-endpoints--energy-types)
  - [Adjacency Energy](#adjacency-energy)
  - [Laplacian Energy](#laplacian-energy)
  - [Dirichlet Energy](#dirichlet-energy)
  - [Quadratic Form Energy](#quadratic-form-energy)
  - [Spectral Entropy Energy](#spectral-entropy-energy)
- [Data Inputs](#data-inputs)

---

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/srikanth-mobius/Graph_Energy_Calculation.git
   cd Graph_Energy_Calculation
   ```

2. **Install Dependencies**:
   It is recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```
   *Note: On first run, the system will download the BERT and GloVe models, which may take some time.*

## Running the Application

Start the server using `uvicorn`:

```bash
uvicorn main:app --reload
```

or simply run the python script:

```bash
python3 main.py
```

The API will be available at `http://localhost:8000`.
Interactive documentation is available at `http://localhost:8000/docs`.

---

## API Endpoints & Energy Types

All endpoints accept a POST request with a JSON body representing the graph structure.

### 1. Adjacency Energy
- **Endpoint**: `/energy/adjacency`
- **Description**: The sum of the absolute values of the eigenvalues of the adjacency matrix $A$.
- **Formula**: $E(G) = \sum_{i=1}^{n} |\lambda_i|$ where $\lambda_i$ are eigenvalues of $A$.
- **Input requirement**: Graph nodes and edges.
- **Output**: Float value (Energy).

### 2. Laplacian Energy
- **Endpoint**: `/energy/laplacian`
- **Description**: Calculated from the eigenvalues of the Laplacian matrix $L = D - A$. It measures the deviation of eigenvalues from the average degree.
- **Formula**: $LE(G) = \sum_{i=1}^{n} |\mu_i - \frac{2m}{n}|$ where $\mu_i$ are eigenvalues of $L$, $m$ is number of edges, $n$ is number of nodes.
- **Output**: Float value.

### 3. Dirichlet Energy
- **Endpoint**: `/energy/dirichlet`
- **Description**: A measure of how much the node embeddings vary across the edges of the graph. It requires node text to generate embeddings (using BERT by default).
- **Formula**: $E_{Dir} = \frac{1}{2} \sum_{i,j} A_{ij} ||f(v_i) - f(v_j)||^2$ where $f(v)$ is the embedding vector for node $v$.
- **Input requirement**: Nodes MUST have a `text` field.
- **Output**: Float value.

### 4. Quadratic Form Energy
- **Endpoint**: `/energy/quadratic`
- **Description**: Mathematically equivalent to Dirichlet energy in this context, computed using the trace of the Laplacian and embedding matrix.
- **Formula**: $Tr(X^T L X)$ where $X$ is the matrix of stacked node embeddings.
- **Input requirement**: Nodes MUST have a `text` field.
- **Output**: Float value.

### 5. Spectral Entropy Energy
- **Endpoint**: `/energy/entropy`
- **Description**: Measures the complexity or disorder of the graph based on the distribution of its Laplacian eigenvalues.
- **Formula**: $H = - \sum p_i \log p_i$ where $p_i$ is the normalized distribution of positive eigenvalues.
- **Output**: Float value.

---

## Data Inputs

All endpoints expect a JSON payload with the following structure:

```json
{
  "nodes": [
    {
      "id": 0,
      "text": "Description of node A"
    },
    {
      "id": 1,
      "text": "Description of node B"
    }
  ],
  "edges": [
    {
      "source": 0,
      "target": 1
    }
  ]
}
```

*   **nodes**: List of objects containing `id` (int) and `text` (string). `text` is crucial for embedding-based energies.
*   **edges**: List of objects defining connections with `source` (int id) and `target` (int id). `weight` is optional; if omitted, it is calculated via Cosine Similarity of node embeddings (if text exists) or defaults to 1.0.
