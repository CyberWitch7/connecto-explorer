from pathlib import Path
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Connecto Explorer", page_icon="🧠", layout="wide")
ROOT = Path(__file__).resolve().parent
D = ROOT / "data"
FILES = {
    "connections": D / "connections.csv.gz",
    "names": D / "names.csv.gz",
    "cell_types": D / "consolidated_cell_types.csv.gz",
    "classification": D / "classification.csv.gz",
    "neurons": D / "neurons.csv.gz",
}
st.title("🧠 Connecto Explorer")
st.caption("Explore the FlyWire FAFB v783 structural connectome by neuron and anatomical neuropil.")

if not FILES["connections"].exists():
    st.error("Missing data/connections.csv.gz. Copy your existing connections file into this project's data folder.")
    st.stop()

@st.cache_data(show_spinner="Loading connectivity data…")
def load_connections(path, mtime):
    cols = pd.read_csv(path, compression="gzip", nrows=0).columns.tolist()
    required = ["pre_root_id", "post_root_id", "syn_count"]
    missing = [c for c in required if c not in cols]
    if missing:
        raise ValueError(f"Missing required connection columns: {missing}")
    use = required + [c for c in ["nt_type", "neuropil"] if c in cols]
    x = pd.read_csv(path, compression="gzip", usecols=use, low_memory=False)
    for c in required:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.dropna(subset=required)
    x = x[(x.syn_count > 0) & (x.pre_root_id > 0) & (x.post_root_id > 0)].copy()
    x["pre_root_id"] = x.pre_root_id.astype("int64")
    x["post_root_id"] = x.post_root_id.astype("int64")
    x["syn_count"] = x.syn_count.astype("int64")
    if "nt_type" not in x: x["nt_type"] = "Unknown"
    if "neuropil" not in x: x["neuropil"] = "Not available"
    x["neuropil"] = x.neuropil.fillna("Unassigned").astype(str)
    return x

@st.cache_data(show_spinner="Loading neuron annotations…")
def load_metadata(specs):
    result = None
    for key, path, mtime in specs:
        try:
            x = pd.read_csv(path, compression="gzip", low_memory=False)
            if "root_id" not in x: continue
            x["root_id"] = pd.to_numeric(x.root_id, errors="coerce")
            x = x.dropna(subset=["root_id"])
            x["root_id"] = x["root_id"].astype("int64")
            x = x.drop_duplicates("root_id")
            if result is None: result = x
            else:
                overlap = [c for c in x.columns if c in result.columns and c != "root_id"]
                result = result.merge(x.drop(columns=overlap), on="root_id", how="outer")
        except Exception as e:
            st.warning(f"Could not load {key}: {e}")
    return result if result is not None else pd.DataFrame(columns=["root_id"])

@st.cache_data(show_spinner="Calculating rankings…")
def rankings(x):
    a = x.groupby("pre_root_id").syn_count.sum()
    b = x.groupby("post_root_id").syn_count.sum()
    z = a.add(b, fill_value=0).sort_values(ascending=False).rename("total_synapse_strength").reset_index()
    z.columns = ["root_id", "total_synapse_strength"]
    z["root_id"] = z.root_id.astype("int64")
    return z

def value(row, key):
    return str(row[key]) if key in row.index and pd.notna(row[key]) and str(row[key]).strip() else "Not annotated"

def neuron_label(row):
    name = value(row, "name")
    return f"{name} · {int(row['root_id']):,}" if name != "Not annotated" else f"Neuron {int(row['root_id']):,}"

def local_graph(x, seed, limit):
    strength = {}
    for r in x[x.pre_root_id == seed].itertuples():
        strength[int(r.post_root_id)] = strength.get(int(r.post_root_id), 0) + int(r.syn_count)
    for r in x[x.post_root_id == seed].itertuples():
        strength[int(r.pre_root_id)] = strength.get(int(r.pre_root_id), 0) + int(r.syn_count)
    strength.pop(int(seed), None)
    nodes = set(sorted(strength, key=strength.get, reverse=True)[:limit]) | {int(seed)}
    e = x[x.pre_root_id.isin(nodes) & x.post_root_id.isin(nodes)]
    e = e.groupby(["pre_root_id","post_root_id"], as_index=False).agg(
        syn_count=("syn_count","sum"),
        nt_type=("nt_type", lambda s: str(s.dropna().mode().iloc[0]) if not s.dropna().mode().empty else "Unknown"))
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    for r in e.itertuples():
        g.add_edge(int(r.pre_root_id), int(r.post_root_id), weight=int(r.syn_count), nt_type=str(r.nt_type))
    return g, e

def draw_graph(g, seed, meta):
    pos = nx.spring_layout(
        g,
        seed=17,
        k=0.9,
        iterations=70,
        weight="weight"
    )

    # Draw all synaptic connections as lines. Arrowheads are added separately
    # so their positions can be kept away from neuron nodes.
    ex, ey, arrows = [], [], []

    for u, v in g.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]

        ex.extend([x0, x1, None])
        ey.extend([y0, y1, None])

        # Put the arrowhead inside the edge rather than on top of the target node.
        # This also makes reciprocal connections (A -> B and B -> A)
        # show their arrowheads at opposite ends of the connection.
        tail_t = 0.58
        head_t = 0.76

        tail_x = x0 + tail_t * (x1 - x0)
        tail_y = y0 + tail_t * (y1 - y0)
        head_x = x0 + head_t * (x1 - x0)
        head_y = y0 + head_t * (y1 - y0)

        arrows.append(
            dict(
                x=head_x,
                y=head_y,
                ax=tail_x,
                ay=tail_y,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.6,
                arrowwidth=1.8,
                arrowcolor="rgba(220,235,255,0.95)"
            )
        )

    edge = go.Scatter(
        x=ex,
        y=ey,
        mode="lines",
        line=dict(width=1, color="rgba(130,150,180,0.35)"),
        hoverinfo="none"
    )

    palette = {
        "ACH": "#55c2d1",
        "GABA": "#b69cff",
        "GLUT": "#f4b860",
        "DA": "#ff8b6a",
        "SER": "#e88ac7",
        "OCT": "#9acb75",
        "Unknown": "#9aa4b2"
    }

    xs, ys, colors, sizes, hovers = [], [], [], [], []

    for n in g.nodes():
        x, y = pos[n]
        xs.append(x)
        ys.append(y)

        r = meta.loc[n] if n in meta.index else pd.Series({"root_id": n})
        nt = value(r, "nt_type")

        colors.append(
            "#ff5d73" if n == seed else palette.get(nt, "#9aa4b2")
        )

        incoming_synapses = sum(
            data["weight"] for _, _, data in g.in_edges(n, data=True)
        )
        outgoing_synapses = sum(
            data["weight"] for _, _, data in g.out_edges(n, data=True)
        )

        hovers.append(
            f"<b>{value(r, 'name')}</b><br>"
            f"Root ID: {n}<br>"
            f"Cell type: {value(r, 'primary_type')}<br>"
            f"Class: {value(r, 'class')}<br>"
            f"Predicted NT: {nt}<br>"
            f"Incoming synapses: {incoming_synapses:,}<br>"
            f"Outgoing synapses: {outgoing_synapses:,}"
        )

        sizes.append(
            19 if n == seed
            else 10 + min(9, (g.in_degree(n) + g.out_degree(n)) / 2)
        )

    node = go.Scatter(
        x=xs,
        y=ys,
        mode="markers",
        hovertext=hovers,
        hoverinfo="text",
        marker=dict(
            size=sizes,
            color=colors,
            line=dict(width=1, color="#172033")
        )
    )

    fig = go.Figure(data=[edge, node])

    fig.update_layout(
        height=650,
        paper_bgcolor="#0e1422",
        plot_bgcolor="#0e1422",
        font=dict(color="#e8edf5"),
        margin=dict(l=5, r=5, t=45, b=5),
        showlegend=False,
        title="Directed connectivity · arrows point presynaptic → postsynaptic",
        annotations=arrows,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False)
    )

    return fig

try:
    conn=load_connections(str(FILES["connections"]),FILES["connections"].stat().st_mtime)
except Exception as e:
    st.error(f"Could not load connections: {e}")
    st.stop()

specs=tuple((k,str(p),p.stat().st_mtime) for k,p in FILES.items() if k!="connections" and p.exists())
md=load_metadata(specs)
if md.empty: md=pd.DataFrame(columns=["root_id"])
meta=md.set_index("root_id",drop=False) if "root_id" in md.columns else pd.DataFrame()

st.sidebar.header("Explorer controls")
st.sidebar.caption("Choose the anatomical neuropil where the synapses in the selected connections occur.")
if conn.neuropil.eq("Not available").all():
    st.sidebar.warning("No neuropil column was found in this connection file; region filtering is unavailable.")
    region="All regions"
    view=conn
else:
    regions=sorted(conn.loc[conn.neuropil!="Unassigned","neuropil"].unique().tolist())
    region=st.sidebar.selectbox("Brain region / neuropil",["All regions"]+regions)
    view=conn if region=="All regions" else conn[conn.neuropil==region]
if view.empty:
    st.warning("No connection rows found for this region.")
    st.stop()

rank=rankings(view)
ids=rank.root_id.astype("int64").tolist()
def option(n):
    r=meta.loc[n] if n in meta.index else pd.Series({"root_id":n})
    return neuron_label(r)
seed=st.sidebar.selectbox("Neuron",ids,format_func=option)
limit=st.sidebar.slider("Maximum neighboring neurons",5,60,25,5)
st.sidebar.divider()
st.sidebar.caption("Metadata files detected")
for k in ["names","cell_types","classification","neurons"]:
    st.sidebar.write(("✓ " if FILES[k].exists() else "○ ")+FILES[k].name)

all_ids=set(view.pre_root_id)|set(view.post_root_id)
pairs=view[["pre_root_id","post_root_id"]].drop_duplicates().shape[0]
a,b,c,d=st.columns(4)
a.metric("Neurons in selection",f"{len(all_ids):,}")
b.metric("Connection rows",f"{len(view):,}")
c.metric("Distinct neuron pairs",f"{pairs:,}")
d.metric("Synapses in selection",f"{int(view.syn_count.sum()):,}")
if region=="All regions":
    st.info("Whole connectome selected. Choose a neuropil above to filter connections to synapses assigned to that anatomical region.")
else:
    st.info(f"Showing synapses assigned to **{region}**. Neurons can extend across multiple neuropils; this filters synapse location, not the entire anatomical extent of each neuron.")

g,edges=local_graph(view,int(seed),limit)
t1,t2,t3,t4=st.tabs(["Network explorer","Neuron profile","Network rankings","Dataset notes"])
with t1:
    left,right=st.columns([3,1])
    with left: st.plotly_chart(draw_graph(g,int(seed),meta),use_container_width=True)
    with right:
        st.subheader("Local network")
        st.metric("Neurons displayed",g.number_of_nodes())
        st.metric("Directed edges",g.number_of_edges())
        st.metric("Synapses displayed",f"{sum(d['weight'] for _,_,d in g.edges(data=True)):,}")
        st.caption("Pink = selected neuron. Other node colors represent predicted neurotransmitter where available.")
with t2:
    r=meta.loc[int(seed)] if int(seed) in meta.index else pd.Series({"root_id":int(seed)})
    st.subheader(neuron_label(r)); st.code(f"Root ID: {int(seed)}")
    a,b,c=st.columns(3)
    a.metric("Incoming partners",g.in_degree(int(seed)))
    b.metric("Outgoing partners",g.out_degree(int(seed)))
    c.metric("Primary cell type",value(r,"primary_type"))
    fields=["name","group","primary_type","additional_type(s)","flow","super_class","class","sub_class","hemilineage","side","nerve","nt_type","nt_type_score"]
    present=[f for f in fields if f in r.index and pd.notna(r[f])]
    if present:
        st.dataframe(pd.DataFrame({"Field":present,"Value":[str(r[f]) for f in present]}),use_container_width=True,hide_index=True)
    else: st.warning("No annotation found for this neuron in the supplied metadata.")
    incoming=edges[edges.post_root_id==int(seed)].sort_values("syn_count",ascending=False)
    outgoing=edges[edges.pre_root_id==int(seed)].sort_values("syn_count",ascending=False)
    a,b=st.columns(2)
    with a:
        st.write("**Incoming connections**")
        st.dataframe(incoming.rename(columns={"pre_root_id":"Source neuron","syn_count":"Synapses"})[["Source neuron","Synapses","nt_type"]],use_container_width=True,hide_index=True)
    with b:
        st.write("**Outgoing connections**")
        st.dataframe(outgoing.rename(columns={"post_root_id":"Target neuron","syn_count":"Synapses"})[["Target neuron","Synapses","nt_type"]],use_container_width=True,hide_index=True)
with t3:
    st.subheader("Highest weighted-degree neurons in selected region")
    top=rank.head(30).merge(md,on="root_id",how="left")
    cols=[c for c in ["name","root_id","primary_type","super_class","nt_type","total_synapse_strength"] if c in top.columns]
    st.dataframe(top[cols].rename(columns={"name":"Neuron name","root_id":"Root ID","primary_type":"Cell type","super_class":"Super class","nt_type":"Predicted NT","total_synapse_strength":"Total synapse strength"}),use_container_width=True,hide_index=True)
    st.subheader("Centrality within displayed local graph")
    n=g.number_of_nodes()
    pr=nx.pagerank(g,weight="weight") if n>1 else {int(seed):1.0}
    bt=nx.betweenness_centrality(g) if n>2 else {node:0.0 for node in g}
    rows=[]
    for node in g:
        r=meta.loc[node] if node in meta.index else pd.Series({"root_id":node})
        rows.append({"Neuron":neuron_label(r),"In-degree":g.in_degree(node),"Out-degree":g.out_degree(node),
            "In-degree centrality":g.in_degree(node)/(n-1) if n>1 else 0,"Out-degree centrality":g.out_degree(node)/(n-1) if n>1 else 0,
            "PageRank":pr[node],"Betweenness centrality":bt[node]})
    st.dataframe(pd.DataFrame(rows).sort_values("PageRank",ascending=False),use_container_width=True,hide_index=True)
    st.caption("Centrality describes this local subgraph, not whole-brain importance.")
with t4:
    st.subheader("Dataset and interpretation")
    st.write("Dataset: FlyWire FAFB v783, female adult fly brain.")
    st.write("A directed edge A → B means presynaptic neuron A connects to postsynaptic neuron B.")
    st.write("The region selector uses the connection table's neuropil field: the region where the synapses are assigned.")
    st.write("A neuron may extend across multiple neuropils. Selecting one neuropil filters synapse locations; it does not imply the whole neuron is confined there.")
    st.write("Neuron names are dataset-provided labels; root IDs remain canonical identifiers.")
    st.write("Neurotransmitter values are predictions unless explicitly identified as verified in source data.")
    st.write("Structural connectivity does not establish neural activity, behaviour or causal influence.")
    st.write("Files detected:",[p.name for p in FILES.values() if p.exists()])
