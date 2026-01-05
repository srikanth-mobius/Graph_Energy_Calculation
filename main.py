
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Any
import utils
import uvicorn

app = FastAPI(title="Graph Energy Calculator", description="API to calculate various graph energies using node embeddings.")

class Node(BaseModel):
    id: int
    label: Optional[str] = None
    text: Optional[str] = None
    # Allow extra fields just in case
    
    class Config:
        extra = "ignore"

class Edge(BaseModel):
    source: int
    target: int
    weight: Optional[float] = None
    
    class Config:
        extra = "ignore"

class GraphInput(BaseModel):
    nodes: List[Node]
    edges: List[Edge]

@app.on_event("startup")
async def startup_event():
    # Pre-load models to avoid timeout on first request
    # This might take a while, but it's better than during a request
    print("Pre-loading models...")
    utils.load_models()
    print("Models ready.")

@app.post("/energy/adjacency", response_model=float, summary="Calculate Adjacency Energy")
async def calculate_adjacency_energy(graph: GraphInput):
    """
    Calculates the graph energy based on the adjacency matrix eigenvalues.
    Sum of absolute eigenvalues.
    """
    try:
        graph_dict = graph.dict()
        energy = utils.energy_adjacency(graph_dict)
        return energy
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/energy/laplacian", response_model=float, summary="Calculate Laplacian Energy")
async def calculate_laplacian_energy(graph: GraphInput):
    """
    Calculates the Laplacian energy.
    Sum of absolute deviations of Laplacian eigenvalues from the average degree.
    """
    try:
        graph_dict = graph.dict()
        energy = utils.energy_laplacian(graph_dict)
        return energy
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/energy/dirichlet", response_model=float, summary="Calculate Dirichlet Energy")
async def calculate_dirichlet_energy(graph: GraphInput):
    """
    Calculates the Dirichlet energy.
    Requires 'text' in nodes to compute embeddings (BERT).
    Energy = 0.5 * sum( A_ij * ||x_i - x_j||^2 )
    """
    try:
        graph_dict = graph.dict()
        energy = utils.energy_dirichlet(graph_dict)
        return energy
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/energy/quadratic", response_model=float, summary="Calculate Quadratic Form Energy")
async def calculate_quadratic_energy(graph: GraphInput):
    """
    Calculates the Quadratic Form Energy.
    Trace(X^T L X).
    Equivalent to Dirichlet Energy in this context.
    """
    try:
        graph_dict = graph.dict()
        energy = utils.energy_quadratic(graph_dict)
        return energy
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/energy/entropy", response_model=float, summary="Calculate Spectral Entropy Energy")
async def calculate_entropy_energy(graph: GraphInput):
    """
    Calculates the Spectral Entropy Energy.
    Entropy of the normalized Laplacian eigenvalues distribution.
    """
    try:
        graph_dict = graph.dict()
        energy = utils.energy_entropy(graph_dict)
        return energy
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
