
# Connecto Explorer

An interactive exploration of neuronal connectivity using graph theory and the FlyWire connectome dataset.

Connecto Explorer represents neurons as nodes and synaptic connections as directed, weighted edges. It provides a way to explore local neuronal networks, filter connections by brain region, and examine basic graph metrics through an interactive interface.

## Features

- Interactive visualization of neuronal connectivity.
- Directed and weighted graph representation.
- Brain region (neuropil) filtering.
- Incoming and outgoing connection exploration.
- Neuron profiles and local network extraction.
- Network analysis using:
  - In-degree and out-degree
  - PageRank
  - Betweenness centrality

## Tech Stack

- Python
- Streamlit
- NetworkX
- Pandas
- NumPy
- Plotly
- SciPy

## Dataset

This project uses the FlyWire FAFB v783 connectome dataset.

The dataset files are not included in this repository. Download the required files from the appropriate FlyWire data release and place them in the `data/` directory.

Required files:

- `connections.csv.gz`
- `names.csv.gz`
- `consolidated_cell_types.csv.gz`
- `classification.csv.gz`
- `neurons.csv.gz`

Keep the files compressed.

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd connecto-explorer
```

Create and activate a virtual environment:

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Add the required dataset files to the `data/` directory.

## Run the Application

```bash
python -m streamlit run app.py
```

## Notes and Limitations

- This project explores structural connectivity, not real-time neuronal activity.
- Synapse counts represent structural connection counts, not direct measurements of functional influence.
- Graph metrics describe network structure and should not be interpreted as definitive measures of biological importance.
- Results depend on the selected brain region and the network extracted for analysis.

## Purpose

A learning-driven project exploring how graph theory and network analysis can be applied to neuroscience data.

