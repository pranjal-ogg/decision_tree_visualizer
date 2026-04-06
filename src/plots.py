import numpy as np
import plotly.graph_objects as go
import plotly.express as px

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

def plot_dist(y_subset, title):
    counts = np.bincount(y_subset, minlength=2)
    fig = go.Figure([go.Bar(x=['Class 0', 'Class 1'], y=counts, marker_color=['blue', 'orange'])])
    fig.update_layout(title=title, height=300, margin=dict(t=40, b=0, l=0, r=0))
    return fig
