"""
Generate architecture pipeline diagram for LA-MMARAG project
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# Create figure and axis
fig, ax = plt.subplots(1, 1, figsize=(14, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis('off')

# Define colors
color_input = '#E8F4F8'
color_processing = '#B3E5FC'
color_agent = '#81D4FA'
color_output = '#4FC3F7'
color_special = '#FFE082'

# Helper function to draw boxes
def draw_box(ax, x, y, width, height, text, color, fontsize=11, bold=False):
    box = FancyBboxPatch((x - width/2, y - height/2), width, height,
                         boxstyle="round,pad=0.1", 
                         edgecolor='black', facecolor=color, linewidth=2)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, 
            weight=weight, wrap=True)

# Helper function to draw arrows
def draw_arrow(ax, x1, y1, x2, y2, label=''):
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle='->', mutation_scale=30, 
                           linewidth=2.5, color='black')
    ax.add_patch(arrow)
    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x + 0.3, mid_y, label, fontsize=9, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Title
ax.text(5, 11.5, 'LA-MMARAG: Multimodal RAG Architectural Pipeline', 
        fontsize=16, weight='bold', ha='center')

# ===== INPUT LAYER =====
ax.text(5, 10.8, '📥 INPUT LAYER', fontsize=12, weight='bold', ha='center')
draw_box(ax, 1.5, 10, 1.8, 0.6, 'PDF Files', color_input, bold=True)
draw_box(ax, 3.5, 10, 1.8, 0.6, 'Text/Markdown', color_input, bold=True)
draw_box(ax, 5.5, 10, 1.8, 0.6, 'DOCX', color_input, bold=True)
draw_box(ax, 7.5, 10, 1.8, 0.6, 'Images', color_input, bold=True)

# ===== INGESTION LAYER =====
draw_arrow(ax, 1.5, 9.7, 1.5, 9.2)
draw_arrow(ax, 3.5, 9.7, 3.5, 9.2)
draw_arrow(ax, 5.5, 9.7, 5.5, 9.2)
draw_arrow(ax, 7.5, 9.7, 7.5, 9.2)

draw_box(ax, 4.5, 8.5, 5, 0.8, 'Document Decomposer Agent\n(Multimodal Ingestion)', 
         color_special, fontsize=11, bold=True)

# ===== INDEXING =====
draw_arrow(ax, 4.5, 8.1, 4.5, 7.5)
draw_box(ax, 4.5, 7, 3.5, 0.8, 'Indexing & Storage\n(BM25 Text Index + Vector DB)', 
         color_processing, fontsize=10, bold=True)

# ===== QUERY PROCESSING LAYER =====
draw_arrow(ax, 4.5, 6.6, 4.5, 6)
ax.text(5, 5.8, '🔍 QUERY PROCESSING LAYER', fontsize=12, weight='bold', ha='center')

draw_box(ax, 4.5, 5.2, 3, 0.7, 'Planner Agent\n(Task Decomposition)', 
         color_agent, fontsize=10, bold=True)

# ===== MULTI-HOP RETRIEVAL =====
draw_arrow(ax, 4.5, 4.85, 4.5, 4.3)
ax.text(5, 4.1, '🔄 MULTI-HOP RETRIEVAL (with Dependency Tracking)', 
        fontsize=11, weight='bold', ha='center')

draw_box(ax, 1.5, 3.3, 2.2, 0.8, 'Text Retriever\n(BM25 + Dense)', 
         color_agent, fontsize=9, bold=True)
draw_box(ax, 4.5, 3.3, 2.2, 0.8, 'Image Retriever\n(Visual Embeddings)', 
         color_agent, fontsize=9, bold=True)
draw_box(ax, 7.5, 3.3, 2.2, 0.8, 'Table Retriever\n(Structured Data)', 
         color_agent, fontsize=9, bold=True)

# ===== FUSION LAYER =====
draw_arrow(ax, 1.5, 2.95, 4.5, 2.4)
draw_arrow(ax, 4.5, 2.95, 4.5, 2.4)
draw_arrow(ax, 7.5, 2.95, 4.5, 2.4)

draw_box(ax, 4.5, 1.9, 3.5, 0.8, 'Fusion Agent\n(Multimodal Integration)', 
         color_agent, fontsize=10, bold=True)

# ===== RERANKING & VALIDATION =====
draw_arrow(ax, 4.5, 1.5, 2.5, 1.0)
draw_arrow(ax, 4.5, 1.5, 6.5, 1.0)

draw_box(ax, 2.5, 0.4, 2, 0.8, 'Reranker Agent\n(Evidence Ranking)', 
         color_agent, fontsize=9, bold=True)
draw_box(ax, 6.5, 0.4, 2, 0.8, 'Validator Agent\n(Fact Checking)', 
         color_agent, fontsize=9, bold=True)

# ===== OUTPUT LAYER =====
# Arrow from reranker and validator to reasoning
draw_arrow(ax, 2.5, 0.0, 4.5, -0.7)
draw_arrow(ax, 6.5, 0.0, 4.5, -0.7)

# Reasoning is below the visible area, so we show it conceptually
ax.text(4.5, -1.0, '⚙️ Reasoning Agent → Answer Generation & Reference Fetching', 
        fontsize=10, weight='bold', ha='center',
        bbox=dict(boxstyle='round', facecolor=color_processing, edgecolor='black', linewidth=2))

# Add legend box
legend_y = 9.5
ax.text(0.3, legend_y, 'Key Features:', fontsize=10, weight='bold')
ax.text(0.3, legend_y - 0.5, '✓ Multi-hop reasoning with dependency tracking', fontsize=8)
ax.text(0.3, legend_y - 0.9, '✓ Modality-specific retrieval & fusion', fontsize=8)
ax.text(0.3, legend_y - 1.3, '✓ Doc-scoped querying for precision', fontsize=8)
ax.text(0.3, legend_y - 1.7, '✓ Reranking & validation for accuracy', fontsize=8)

plt.tight_layout()
plt.savefig(r'Documentation\architecture_pipeline.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("✅ Architecture pipeline diagram saved to Documentation/architecture_pipeline.png")
plt.close()
