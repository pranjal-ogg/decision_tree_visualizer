import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree as sklearn_tree

from src.metrics import gini, entropy
from src.plots import plot_decision_boundary, plot_dist


def render_data_splits(X, y):
    st.header("1. Data & Splits")
    st.info("**What should you observe?** A decision tree tries to separate classes by drawing straight horizontal or vertical lines. Move the slider to see how different split lines partition our dataset.")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        feature_idx = st.selectbox("Select Feature to Split", [0, 1], format_func=lambda x: f"Feature {x} ({'X-axis' if x==0 else 'Y-axis'})")
        min_val, max_val = float(X[:, feature_idx].min()), float(X[:, feature_idx].max())
        split_val = st.slider("Split Threshold", min_val, max_val, (min_val+max_val)/2, step=0.1)
        
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=X[y==0, 0], y=X[y==0, 1], mode='markers', name='Class 0', marker=dict(color='blue', size=8, line=dict(width=1, color='DarkSlateGrey'))))
        fig.add_trace(go.Scatter(x=X[y==1, 0], y=X[y==1, 1], mode='markers', name='Class 1', marker=dict(color='orange', size=8, line=dict(width=1, color='DarkSlateGrey'))))
        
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

def render_impurity(X, y):
    st.header("2. Impurity Calculation")
    st.info("**What should you observe?** Notice how a good split heavily reduces the 'impurity' (the mix of classes). The goal of a split is to create child nodes with as pure distributions as possible. A perfect node has an impurity of 0.")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        feature_idx = st.selectbox("Feature to Split (for testing impurity)", [0, 1], format_func=lambda x: f"Feature {x}")
        min_val, max_val = float(X[:, feature_idx].min()), float(X[:, feature_idx].max())
        split_val = st.slider("Select Trial Threshold", min_val, max_val, (min_val+max_val)/2, step=0.1)
        criterion = st.radio("Select Impurity Metric", ["Gini", "Entropy"], horizontal=True)
    
    with col2:    
        metric_fn = gini if criterion == "Gini" else entropy
        left_mask = X[:, feature_idx] <= split_val
        right_mask = ~left_mask
        
        y_left, y_right = y[left_mask], y[right_mask]
        parent_imp, left_imp, right_imp = metric_fn(y), metric_fn(y_left), metric_fn(y_right)
        
        weighted_imp = (len(y_left) * left_imp + len(y_right) * right_imp) / len(y) if len(y) > 0 else 0
        gain = parent_imp - weighted_imp
        
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Parent Node", f"{parent_imp:.3f}")
        c2.metric(f"Left Region", f"{left_imp:.3f}", delta=f"{(len(y_left))} pts", delta_color="off")
        c3.metric(f"Right Region", f"{right_imp:.3f}", delta=f"{(len(y_right))} pts", delta_color="off")
        st.markdown(f"### **Information Gain :** `{gain:.4f}`")
    
    bc1, bc2, bc3 = st.columns(3)
    bc1.plotly_chart(plot_dist(y, "Parent Node"), use_container_width=True)
    bc2.plotly_chart(plot_dist(y_left, "Left Child"), use_container_width=True)
    bc3.plotly_chart(plot_dist(y_right, "Right Child"), use_container_width=True)

def render_best_split(X, y):
    st.header("3. Finding the Best Split")
    st.info("**What should you observe?** The algorithm evaluates all candidate thresholds and picks the one minimizing overall split impurity.")
    
    col_a, col_b = st.columns(2)
    with col_a:
        best_gain = -1
        best_f, best_t = None, None
        results = []
        
        for f in [0, 1]:
            for t in np.unique(X[:, f]):
                l_mask, r_mask = X[:, f] <= t, X[:, f] > t
                if sum(l_mask) == 0 or sum(r_mask) == 0: continue
                
                w_imp = (sum(l_mask)*gini(y[l_mask]) + sum(r_mask)*gini(y[r_mask])) / len(y)
                current_gain = gini(y) - w_imp
                
                if current_gain > 0: results.append((f, t, current_gain))
                if current_gain > best_gain: best_gain, best_f, best_t = current_gain, f, t
                    
        st.success(f"**Optimal Split Strategy found:** Feature {best_f} at threshold {best_t:.3f} | Gain: {best_gain:.4f}")
        
        res_df = pd.DataFrame(results, columns=['Feature', 'Threshold', 'Gain'])
        res_df['Feature Name'] = res_df['Feature'].map({0: 'Feature 0', 1: 'Feature 1'})
        fig_gain = px.scatter(res_df, x='Threshold', y='Gain', color='Feature Name', title="Candidate Splits: Gain vs Threshold")
        if best_t is not None: fig_gain.add_vline(x=best_t, line_dash='dash', line_color='red')
        fig_gain.update_layout(height=350, margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_gain, use_container_width=True)

    with col_b:
        fig_best = go.Figure()
        fig_best.add_trace(go.Scatter(x=X[y==0, 0], y=X[y==0, 1], mode='markers', name='Class 0', marker=dict(color='blue', size=8, line=dict(width=1, color='DarkSlateGrey'))))
        fig_best.add_trace(go.Scatter(x=X[y==1, 0], y=X[y==1, 1], mode='markers', name='Class 1', marker=dict(color='orange', size=8, line=dict(width=1, color='DarkSlateGrey'))))
        
        if best_f == 0:
            fig_best.add_vline(x=best_t, line_dash="solid", line_width=4, line_color="red")
            fig_best.add_vrect(x0=X[:, 0].min() - 1, x1=best_t, fillcolor="blue", opacity=0.1, layer="below")
            fig_best.add_vrect(x0=best_t, x1=X[:, 0].max() + 1, fillcolor="orange", opacity=0.1, layer="below")
        elif best_f == 1:
            fig_best.add_hline(y=best_t, line_dash="solid", line_width=4, line_color="red")
            fig_best.add_hrect(y0=X[:, 1].min() - 1, y1=best_t, fillcolor="blue", opacity=0.1, layer="below")
            fig_best.add_hrect(y0=best_t, y1=X[:, 1].max() + 1, fillcolor="orange", opacity=0.1, layer="below")
        
        fig_best.update_layout(title="Best Split Boundary", height=450, margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig_best, use_container_width=True)

def render_tree_growth(X, y, max_depth, min_samples_split):
    st.header("4. Tree Growth Process")
    st.info("**What should you observe?** A complete tree is grown recursively up to the mapped constraints.")
    clf_view = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, random_state=42)
    clf_view.fit(X, y)
    
    st.write(f"Tree configured to **Max Depth**: {max_depth}")
    fig_tree, ax_tree = plt.subplots(figsize=(15, 8))
    sklearn_tree.plot_tree(clf_view, filled=True, ax=ax_tree, feature_names=["Feature 0", "Feature 1"], class_names=["Class 0", "Class 1"], rounded=True, precision=2)
    st.pyplot(fig_tree)

def render_prediction_path(X, y, max_depth, min_samples_split):
    st.header("5. Prediction Path Walkthrough")
    st.info("**What should you observe?** Pick any point to trace how it cascades through the decision paths.")
    
    clf_full = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, random_state=42)
    clf_full.fit(X, y)
    idx = st.slider("Select Data Point Index", 0, len(X)-1, 0)
    pt_x, pt_y_true = X[idx], y[idx]
    
    col_pp1, col_pp2 = st.columns([1, 1])
    with col_pp1:
        st.markdown(f"### Selected Data Details:\n* **F0:** `{pt_x[0]:.3f}`\n* **F1:** `{pt_x[1]:.3f}`\n* True Class: {pt_y_true}")
        path = clf_full.decision_path(pt_x.reshape(1, -1)).indices
        tree = clf_full.tree_
        
        for step, node_id in enumerate(path):
            if tree.children_left[node_id] == tree.children_right[node_id]:
                val = tree.value[node_id][0]
                pred_class = np.argmax(val)
                st.success(f"**Step {step+1}: Leaf Node {node_id}** -> Reached leaf. Prediction: **Class {pred_class}**")
            else:
                feature_idx = tree.feature[node_id]
                thresh = tree.threshold[node_id]
                if pt_x[feature_idx] <= thresh:
                    st.info(f"**Step {step+1}: Node {node_id}** -> Feature {feature_idx} ({pt_x[feature_idx]:.3f}) <= {thresh:.3f}? Yes. Go Left.")
                else:
                    st.warning(f"**Step {step+1}: Node {node_id}** -> Feature {feature_idx} ({pt_x[feature_idx]:.3f}) <= {thresh:.3f}? No. Go Right.")
    
    with col_pp2:
        fig_path = plot_decision_boundary(clf_full, X, y, "Point inside Decision Space")
        fig_path.add_trace(go.Scatter(x=[pt_x[0]], y=[pt_x[1]], mode='markers', name='Selected Point', marker=dict(color='yellow', size=15, symbol='star', line=dict(width=2, color='black'))))
        st.plotly_chart(fig_path, use_container_width=True)

def render_overfitting(X, y):
    st.header("6. Overfitting Demonstration")
    c_over1, c_over2 = st.columns(2)
    with c_over1:
        clf_shallow = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X, y)
        st.plotly_chart(plot_decision_boundary(clf_shallow, X, y, "Shallow Tree (Max Depth=2)"), use_container_width=True)
    with c_over2:
        clf_deep = DecisionTreeClassifier(max_depth=None, random_state=42).fit(X, y)
        st.plotly_chart(plot_decision_boundary(clf_deep, X, y, "Unrestricted Tree (Overfit)"), use_container_width=True)

def render_pruning(X, y, max_depth, min_samples_split, enable_pruning):
    st.header("7. Pruning Impact")
    if not enable_pruning:
        st.warning("Pruning toggled off in the Sidebar constraints! Turn it on to see the effect.")
    else:
        c_prune1, c_prune2 = st.columns(2)
        with c_prune1:
            clf_unpruned = DecisionTreeClassifier(random_state=42).fit(X, y)
            st.plotly_chart(plot_decision_boundary(clf_unpruned, X, y, "Unpruned Boundary"), use_container_width=True)
        with c_prune2:
            clf_pruned = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, random_state=42).fit(X, y)
            st.plotly_chart(plot_decision_boundary(clf_pruned, X, y, f"Pruned (depth={max_depth})"), use_container_width=True)

