import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree as sklearn_tree

# --- CONFIGURATION ---
st.set_page_config(page_title="Decision Tree Visualizer", layout="wide", initial_sidebar_state="expanded")

# --- DATA GENERATION ---
@st.cache_data
def load_data(n_samples, noise):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_clusters_per_class=1,
        flip_y=noise,
        class_sep=1.5,
        random_state=42
    )
    return X, y

# --- IMPURITY FUNCTIONS ---
def gini(y):
    if len(y) == 0: return 0.0
    p = np.bincount(y, minlength=2) / len(y)
    return 1 - np.sum(p**2)

def entropy(y):
    if len(y) == 0: return 0.0
    p = np.bincount(y, minlength=2) / len(y)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

def plot_decision_boundary(clf, X, y, title):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                         np.arange(y_min, y_max, 0.05))
                         
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    fig = go.Figure()
    fig.add_trace(go.Contour(
        x=np.arange(x_min, x_max, 0.05), 
        y=np.arange(y_min, y_max, 0.05),
        z=Z, 
        colorscale=[[0, 'rgba(0,0,255,0.2)'], [1, 'rgba(255,165,0,0.2)']], 
        showscale=False,
        hoverinfo='skip'
    ))
    
    fig.add_trace(go.Scatter(x=X[y==0, 0], y=X[y==0, 1], mode='markers', name='Class 0', 
                             marker=dict(color='blue', size=8, line=dict(width=1, color='DarkSlateGrey'))))
    fig.add_trace(go.Scatter(x=X[y==1, 0], y=X[y==1, 1], mode='markers', name='Class 1', 
                             marker=dict(color='orange', size=8, line=dict(width=1, color='DarkSlateGrey'))))
                             
    fig.update_layout(title=title, width=600, height=500, margin=dict(l=20, r=20, t=50, b=20))
    return fig

# --- MAIN APP LOGIC ---
def main():
    st.title("🌳 Decision Tree Visualizer")
    st.markdown("Understand how decision trees work step-by-step through interactive visual explanations.")

    # --- SIDEBAR ---
    st.sidebar.header("1. Dataset Controls")
    n_samples = st.sidebar.slider("Number of samples", 50, 500, 200, 50, help="Total number of points in the dataset.")
    noise_level = st.sidebar.slider("Noise Level", 0.0, 0.5, 0.05, 0.05, help="Amount of random mislabels introduced.")

    st.sidebar.header("2. Model Parameters")
    max_depth = st.sidebar.slider("Max Depth", 1, 10, 3, help="Maximum depth of the tree.")
    min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2, help="Minimum samples required to split an internal node.")

    st.sidebar.header("3. Extra Toggles")
    enable_pruning = st.sidebar.toggle("Enable Pruning Demo", False, help="See how pruning changes the tree.")

    X, y = load_data(n_samples, noise_level)

    # --- TABS ---
    tabs = st.tabs([
        "1. Data & Splits",
        "2. Impurity",
        "3. Best Split",
        "4. Tree Growth",
        "5. Prediction Path",
        "6. Overfitting",
        "7. Noise & Pruning"
    ])

    # 1. Data & Splits
    with tabs[0]:
        st.header("1. Data & Splits")
        st.info("**What should you observe?** A decision tree tries to separate classes by drawing straight horizontal or vertical lines (if working with 2D features feature). Move the slider to see how different split lines partition our dataset.")
        
        col1, col2 = st.columns([1, 2])
        with col1:
            feature_idx = st.selectbox("Select Feature to Split", [0, 1], format_func=lambda x: f"Feature {x} ({'X-axis' if x==0 else 'Y-axis'})")
            min_val, max_val = float(X[:, feature_idx].min()), float(X[:, feature_idx].max())
            split_val = st.slider("Split Threshold", min_val, max_val, (min_val+max_val)/2, step=0.1)
            
        with col2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=X[y==0, 0], y=X[y==0, 1], mode='markers', name='Class 0', 
                                     marker=dict(color='blue', size=8, line=dict(width=1, color='DarkSlateGrey'))))
            fig.add_trace(go.Scatter(x=X[y==1, 0], y=X[y==1, 1], mode='markers', name='Class 1', 
                                     marker=dict(color='orange', size=8, line=dict(width=1, color='DarkSlateGrey'))))
            
            if feature_idx == 0:
                fig.add_vline(x=split_val, line_dash="dash", line_color="green", annotation_text="Split Threshold")
                fig.add_vrect(x0=min_val - 1, x1=split_val, fillcolor="blue", opacity=0.1, layer="below")
                fig.add_vrect(x0=split_val, x1=max_val + 1, fillcolor="orange", opacity=0.1, layer="below")
            else:
                fig.add_hline(y=split_val, line_dash="dash", line_color="green", annotation_text="Split Threshold")
                fig.add_hrect(y0=min_val - 1, y1=split_val, fillcolor="blue", opacity=0.1, layer="below")
                fig.add_hrect(y0=split_val, y1=max_val + 1, fillcolor="orange", opacity=0.1, layer="below")
            
            fig.update_layout(height=450, margin=dict(l=20, r=20, t=20, b=20), xaxis_title="Feature 0", yaxis_title="Feature 1")
            st.plotly_chart(fig, use_container_width=True)

    # 2. Impurity
    with tabs[1]:
        st.header("2. Impurity Calculation")
        st.info("**What should you observe?** Notice how a good split heavily reduces the 'impurity' (the mix of classes). The goal of a split is to create child nodes with as pure distributions as possible. A perfect node has an impurity of 0.")
        
        criterion = st.radio("Select Impurity Metric", ["Gini", "Entropy"], horizontal=True)
        metric_fn = gini if criterion == "Gini" else entropy
        
        left_mask = X[:, feature_idx] <= split_val
        right_mask = ~left_mask
        
        y_left = y[left_mask]
        y_right = y[right_mask]
        
        parent_imp = metric_fn(y)
        left_imp = metric_fn(y_left)
        right_imp = metric_fn(y_right)
        
        weighted_imp = (len(y_left) * left_imp + len(y_right) * right_imp) / len(y) if len(y) > 0 else 0
        gain = parent_imp - weighted_imp
        
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Parent Node {criterion}", f"{parent_imp:.3f}", delta="Original Impurity", delta_color="off")
        c2.metric(f"Left Region {criterion}", f"{left_imp:.3f}", delta=f"{(len(y_left))} points", delta_color="off")
        c3.metric(f"Right Region {criterion}", f"{right_imp:.3f}", delta=f"{(len(y_right))} points", delta_color="off")
        
        st.markdown(f"### **Information Gain :** `{gain:.4f}`")
        st.caption("Information Gain is the reduction in impurity after the standard split (Parent - Weighted Average of Children). Higher is better!")
        
        def plot_dist(y_subset, title):
            counts = np.bincount(y_subset, minlength=2)
            fig = go.Figure([go.Bar(x=['Class 0', 'Class 1'], y=counts, marker_color=['blue', 'orange'])])
            fig.update_layout(title=title, height=300, margin=dict(t=40, b=0, l=0, r=0))
            return fig
        
        bc1, bc2, bc3 = st.columns(3)
        bc1.plotly_chart(plot_dist(y, "Parent Node Distribution"), use_container_width=True)
        bc2.plotly_chart(plot_dist(y_left, "Left Child Distribution"), use_container_width=True)
        bc3.plotly_chart(plot_dist(y_right, "Right Child Distribution"), use_container_width=True)

    # 3. Best Split
    with tabs[2]:
        st.header("3. Finding the Best Split")
        st.info("**What should you observe?** The algorithm evaluates many possible candidate split thresholds and systematically picks the one that maximizes Information Gain.")
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.write("Evaluating threshold candidates for both features to maximize Gini gain...")
            best_gain = -1
            best_f = None
            best_t = None
            
            results = []
            
            for f in [0, 1]:
                thresholds = np.unique(X[:, f])
                for t in thresholds:
                    l_mask = X[:, f] <= t
                    r_mask = ~l_mask
                    if sum(l_mask) == 0 or sum(r_mask) == 0: continue
                    
                    p_imp = gini(y)
                    l_imp = gini(y[l_mask])
                    r_imp = gini(y[r_mask])
                    w_imp = (sum(l_mask)*l_imp + sum(r_mask)*r_imp) / len(y)
                    current_gain = p_imp - w_imp
                    
                    if current_gain > 0:
                        results.append((f, t, current_gain))
                    if current_gain > best_gain:
                        best_gain = current_gain
                        best_f = f
                        best_t = t
                        
            st.success(f"**Optimal Split Strategy found:** Feature {best_f} at threshold {best_t:.3f} with Information Gain of {best_gain:.4f}")
            
            res_df = pd.DataFrame(results, columns=['Feature', 'Threshold', 'Gain'])
            res_df['Feature Name'] = res_df['Feature'].map({0: 'Feature 0', 1: 'Feature 1'})
            
            fig_gain = px.scatter(res_df, x='Threshold', y='Gain', color='Feature Name', 
                                  title="Candidate Splits: Information Gain vs Threshold",
                                  labels={'Threshold': 'Split Value', 'Gain': 'Information Gain'})
            if best_t is not None:
                fig_gain.add_vline(x=best_t, line_dash='dash', line_color='red', annotation_text="Best Split")
            fig_gain.update_layout(height=350, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig_gain, use_container_width=True)

        with col_b:
            fig_best = go.Figure()
            fig_best.add_trace(go.Scatter(x=X[y==0, 0], y=X[y==0, 1], mode='markers', name='Class 0', 
                                          marker=dict(color='blue', size=8, line=dict(width=1, color='DarkSlateGrey'))))
            fig_best.add_trace(go.Scatter(x=X[y==1, 0], y=X[y==1, 1], mode='markers', name='Class 1', 
                                          marker=dict(color='orange', size=8, line=dict(width=1, color='DarkSlateGrey'))))
            
            if best_f == 0:
                fig_best.add_vline(x=best_t, line_dash="solid", line_width=4, line_color="red", annotation_text="Best Split")
                fig_best.add_vrect(x0=X[:, 0].min() - 1, x1=best_t, fillcolor="blue", opacity=0.1, layer="below")
                fig_best.add_vrect(x0=best_t, x1=X[:, 0].max() + 1, fillcolor="orange", opacity=0.1, layer="below")
            elif best_f == 1:
                fig_best.add_hline(y=best_t, line_dash="solid", line_width=4, line_color="red", annotation_text="Best Split")
                fig_best.add_hrect(y0=X[:, 1].min() - 1, y1=best_t, fillcolor="blue", opacity=0.1, layer="below")
                fig_best.add_hrect(y0=best_t, y1=X[:, 1].max() + 1, fillcolor="orange", opacity=0.1, layer="below")
            
            fig_best.update_layout(title="Decision Boundary of the Best Split", height=450, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig_best, use_container_width=True)

    # 4. Tree Growth
    with tabs[3]:
        st.header("4. Tree Growth Process")
        st.info("**What should you observe?** A complete tree is grown recursively. It takes the best split, divides the data, and then attempts to find the best split on the fragmented data up to the `Max Depth` you selected.")
        
        clf_view = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, random_state=42)
        clf_view.fit(X, y)
        
        st.write(f"Displaying Tree configuration for **Max Depth**: {max_depth}")
        fig_tree, ax_tree = plt.subplots(figsize=(15, 8))
        sklearn_tree.plot_tree(clf_view, filled=True, ax=ax_tree, feature_names=["Feature 0", "Feature 1"], 
                               class_names=["Class 0", "Class 1"], rounded=True, precision=2, proportion=False)
        st.pyplot(fig_tree)

    # 5. Prediction Path
    with tabs[4]:
        st.header("5. Prediction Path Walkthrough")
        st.info("**What should you observe?** Here you can pinpoint how a single test sample cascades down from the root to a single leaf relying strictly on 'if-else' rules.")
        
        clf_full = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, random_state=42)
        clf_full.fit(X, y)
        
        idx = st.slider("Select an underlying Data Point by Index", 0, len(X)-1, 0)
        pt_x, pt_y_true = X[idx], y[idx]
        
        col_pp1, col_pp2 = st.columns([1, 1])
        
        with col_pp1:
            st.markdown(f"### Sample Details")
            st.write(f"- **Feature 0:** `{pt_x[0]:.3f}`")
            st.write(f"- **Feature 1:** `{pt_x[1]:.3f}`")
            st.write(f"- **True Class:** `Class {pt_y_true}`")
            
            path = clf_full.decision_path(pt_x.reshape(1, -1)).indices
            tree = clf_full.tree_
            
            st.markdown("### Traversing the Tree Nodes:")
            for step, node_id in enumerate(path):
                if tree.children_left[node_id] == tree.children_right[node_id]: # Leaf node
                    val = tree.value[node_id][0]
                    pred_class = np.argmax(val)
                    st.success(f"**Step {step+1}: Leaf Node {node_id}** -> Reached leaf. Prediction: **Class {pred_class}** (Samples per class in leaf: {val})")
                else:
                    feature_idx = tree.feature[node_id]
                    thresh = tree.threshold[node_id]
                    if pt_x[feature_idx] <= thresh:
                        st.info(f"**Step {step+1}: Node {node_id}** -> Is Feature {feature_idx} <= {thresh:.3f}? Yes ({pt_x[feature_idx]:.3f} <= {thresh:.3f}). Go Left.")
                    else:
                        st.warning(f"**Step {step+1}: Node {node_id}** -> Is Feature {feature_idx} <= {thresh:.3f}? No ({pt_x[feature_idx]:.3f} > {thresh:.3f}). Go Right.")
        
        with col_pp2:
            fig_path = plot_decision_boundary(clf_full, X, y, "Point in Decision Space")
            fig_path.add_trace(go.Scatter(x=[pt_x[0]], y=[pt_x[1]], mode='markers', name='Selected Point',
                                          marker=dict(color='yellow', size=15, symbol='star', line=dict(width=2, color='black'))))
            st.plotly_chart(fig_path, use_container_width=True)

    # 6. Overfitting
    with tabs[5]:
        st.header("6. Overfitting Demonstration")
        st.info("**What should you observe?** A tree with high `max_depth` fits perfectly to the training data, capturing the noise leading to complex, jagged decision boundaries. A shallower tree generalizes better!")
        
        c_over1, c_over2 = st.columns(2)
        
        with c_over1:
            clf_shallow = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X, y)
            st.plotly_chart(plot_decision_boundary(clf_shallow, X, y, "Shallow Tree (Max Depth = 2)"), use_container_width=True)
            st.metric("Training Accuracy (Shallow)", f"{clf_shallow.score(X, y)*100:.2f}%")
            
        with c_over2:
            clf_deep = DecisionTreeClassifier(max_depth=None, random_state=42).fit(X, y)
            st.plotly_chart(plot_decision_boundary(clf_deep, X, y, "Deep Tree (No Depth Limit)"), use_container_width=True)
            st.metric("Training Accuracy (Deep)", f"{clf_deep.score(X, y)*100:.2f}%")
            
    # 7. Noise & Pruning
    with tabs[6]:
        st.header("7. Impact of Noise & Overcoming it with Pruning")
        st.info("**What should you observe?** Pruning (limiting max depth or min samples per split) acts as regularization. It restricts the tree from growing highly tailored sub-branches for a few noisy points.")
        
        if enable_pruning:
            c_prune1, c_prune2 = st.columns(2)
            with c_prune1:
                clf_unpruned = DecisionTreeClassifier(random_state=42).fit(X, y)
                st.plotly_chart(plot_decision_boundary(clf_unpruned, X, y, "Unpruned Tree (Will Overfit Noise)"), use_container_width=True)
                st.write(f"**Total Nodes:** {clf_unpruned.tree_.node_count}")
            with c_prune2:
                clf_pruned = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, random_state=42).fit(X, y)
                st.plotly_chart(plot_decision_boundary(clf_pruned, X, y, f"Pruned Tree (max_depth={max_depth}, min_split={min_samples_split})"), use_container_width=True)
                st.write(f"**Total Nodes:** {clf_pruned.tree_.node_count}")
        else:
            st.warning("Pruning demo is currently disabled. Toggle 'Enable Pruning Demo' in the sidebar to view this feature.")

if __name__ == "__main__":
    main()
