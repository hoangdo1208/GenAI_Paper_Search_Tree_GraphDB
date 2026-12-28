# ==============================================================================
# Học Viên: Đỗ Mạnh Hoàng
# MSHV: 25c02032
# Lớp: K35 - Ngành Khoa Học Tích Hợp
# Đại học: Đại học Khoa Học Tự Nhiên - Đại học Quốc Gia thành phố Hồ Chí Minh
# ==============================================================================

"""
Mô-đun xây dựng Đồ thị Tri thức Khoa học (Knowledge Graph) từ dữ liệu 100 bài báo
ACL (2023–2025) và tự động xuất ra ứng dụng web tương tác (HTML + D3.js v7).

Kiến trúc OOP gồm các lớp:
    - Paper: Đại diện cho một bài báo khoa học (Node).
    - Edge: Đại diện cho một mối quan hệ giữa hai bài báo (Edge).
    - TopicClassifier: Phân loại chủ đề nghiên cứu dựa trên tiêu đề.
    - GraphBuilder: Đọc CSV, tính TF-IDF, phát hiện đồng tác giả và dựng đồ thị.
    - HTMLGraphExporter: Chứa sẵn template HTML/D3.js v7 và xuất file web tương tác.
    - KnowledgeGraphApp: Lớp điều phối toàn bộ quy trình (Controller).
"""

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Set, Tuple, Any, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==============================================================================
# LỚP MÔ HÌNH DỮ LIỆU (DATA MODELS)
# ==============================================================================

@dataclass
class Paper:
    """
    Đại diện cho một đỉnh (Node) trên đồ thị tri thức bài báo khoa học.
    """
    id: int
    title: str
    authors: str
    year: int
    conf: str
    topic: str
    url: str
    pdf: str
    sizeKb: float
    kws: List[str] = field(default_factory=list)
    degree: int = 0

    def get_author_set(self) -> Set[str]:
        """Trả về tập hợp tên tác giả (chữ thường, đã loại bỏ khoảng trắng thừa)."""
        if not self.authors:
            return set()
        return {a.strip().lower() for a in str(self.authors).split(',') if a.strip()}

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi đối tượng Paper thành dictionary để xuất JSON."""
        return asdict(self)


@dataclass
class Edge:
    """
    Đại diện cho một cạnh (Edge) biểu diễn mối quan hệ giữa hai bài báo.
    """
    source: int
    target: int
    weight: float
    titleSim: float
    sharedAuthors: int
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi đối tượng Edge thành dictionary để xuất JSON."""
        return asdict(self)


# ==============================================================================
# LỚP PHÂN LOẠI CHỦ ĐỀ (TOPIC CLASSIFIER)
# ==============================================================================

class TopicClassifier:
    """
    Phân loại bài báo khoa học vào 6 nhóm chủ đề nghiên cứu chính
    dựa trên bộ từ khóa đặc trưng trong tiêu đề.
    """

    TOPIC_KEYWORDS: Dict[str, List[str]] = {
        'LLMs & Reasoning': [
            'llm', 'large language model', 'language model', 'gpt', 'prompt',
            'instruction', 'rag', 'hallucinat', 'reasoning', 'chain-of-thought'
        ],
        'Multimodal & Vision': [
            'multimodal', 'vision', 'image', 'visual', 'video', 'audio',
            'speech', 'diffusion', '3d', 'point cloud'
        ],
        'Safety & Robustness': [
            'attack', 'adversarial', 'robust', 'safety', 'bias', 'fair',
            'privacy', 'unlearn', 'watermark', 'jailbreak', 'defense', 'alignment'
        ],
        'RL, Agents & Graph': [
            'graph', 'reinforcement', 'agent', 'planning', 'optimiz',
            'control', 'policy', 'bandit', 'causal'
        ],
        'NLP & Generation': [
            'translation', 'dialogue', 'summar', 'sentiment', 'question', 'qa',
            'lyrics', 'generation', 'text', 'nlp', 'parsing', 'entity',
            'relation', 'retrieval'
        ],
    }
    DEFAULT_TOPIC: str = 'Theory & ML Foundations'

    @classmethod
    def classify(cls, title: str) -> str:
        """
        Xác định chủ đề của một bài báo dựa trên tiêu đề.

        Args:
            title: Tiêu đề bài báo khoa học.

        Returns:
            Tên chủ đề tương ứng.
        """
        title_lower = str(title).lower()
        for topic, keywords in cls.TOPIC_KEYWORDS.items():
            if any(kw in title_lower for kw in keywords):
                return topic
        return cls.DEFAULT_TOPIC


# ==============================================================================
# LỚP XÂY DỰNG ĐỒ THỊ (GRAPH BUILDER)
# ==============================================================================

class GraphBuilder:
    """
    Xử lý dữ liệu CSV, trích xuất đặc trưng TF-IDF, phát hiện mối quan hệ
    đồng tác giả và tương đồng nội dung để xây dựng đồ thị tri thức.
    """

    def __init__(
        self,
        csv_path: str,
        max_features: int = 600,
        ngram_range: Tuple[int, int] = (1, 2),
        sim_threshold: float = 0.14,
        top_k_keywords: int = 4,
    ) -> None:
        """
        Khởi tạo GraphBuilder với các tham số cấu hình.

        Args:
            csv_path: Đường dẫn tới file CSV metadata bài báo.
            max_features: Số lượng đặc trưng tối đa cho TF-IDF.
            ngram_range: Phạm vi n-gram cho TF-IDF.
            sim_threshold: Ngưỡng tương đồng cosine tối thiểu để tạo cạnh.
            top_k_keywords: Số từ khóa nổi bật trích xuất cho mỗi bài báo.
        """
        self.csv_path = csv_path
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.sim_threshold = sim_threshold
        self.top_k_keywords = top_k_keywords

        self.df: pd.DataFrame = pd.DataFrame()
        self.nodes: List[Paper] = []
        self.edges: List[Edge] = []
        self.title_sim: np.ndarray = np.array([])

    def load_data(self) -> None:
        """Đọc dữ liệu từ file CSV và xử lý giá trị thiếu."""
        self.df = pd.read_csv(self.csv_path)
        self.df['authors'] = self.df['authors'].fillna('')
        self.df['topic'] = self.df['title'].apply(TopicClassifier.classify)

    def _compute_tfidf_and_keywords(self) -> List[List[str]]:
        """Tính ma trận TF-IDF, ma trận tương đồng cosine và trích xuất từ khóa."""
        vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=self.max_features,
            ngram_range=self.ngram_range,
        )
        tfidf_matrix = vectorizer.fit_transform(self.df['title'])
        self.title_sim = cosine_similarity(tfidf_matrix)

        feature_names = vectorizer.get_feature_names_out()
        keywords_per_paper: List[List[str]] = []
        for i in range(len(self.df)):
            row = tfidf_matrix[i].toarray().flatten()
            top_idx = row.argsort()[-self.top_k_keywords:][::-1]
            kws = [str(feature_names[idx]) for idx in top_idx if row[idx] > 0]
            keywords_per_paper.append(kws)
        return keywords_per_paper

    def _build_nodes(self, keywords_list: List[List[str]]) -> None:
        """Khởi tạo danh sách các đỉnh (Paper)."""
        self.nodes = []
        for i in range(len(self.df)):
            row = self.df.iloc[i]
            paper = Paper(
                id=int(i),
                title=str(row['title']),
                authors=str(row['authors']),
                year=int(row['year']),
                conf=str(row['conference']),
                topic=str(row['topic']),
                url=str(row['url']),
                pdf=str(row['pdf_url']),
                sizeKb=float(row['file_size_kb']),
                kws=keywords_list[i],
                degree=0,
            )
            self.nodes.append(paper)

    def _build_edges(self) -> None:
        """Xây dựng danh sách các cạnh (Edge) dựa trên đồng tác giả và TF-IDF."""
        n = len(self.nodes)
        author_sets = [node.get_author_set() for node in self.nodes]
        edges_dict: Dict[Tuple[int, int], Edge] = {}

        # Bước 1: Tạo cạnh khi có đồng tác giả hoặc tương đồng TF-IDF >= ngưỡng
        for i in range(n):
            for j in range(i + 1, n):
                t_sim = float(self.title_sim[i, j])
                shared_authors = author_sets[i] & author_sets[j]
                if shared_authors or t_sim >= self.sim_threshold:
                    base_score = (0.55 + 0.1 * len(shared_authors)) if shared_authors else 0.0
                    weight = round(min(base_score + t_sim, 1.0), 3)

                    reasons: List[str] = []
                    if shared_authors:
                        reasons.append(f"Đồng tác giả ({len(shared_authors)})")
                    if t_sim >= self.sim_threshold:
                        reasons.append(f"Tương đồng TF-IDF ({t_sim:.2f})")

                    edges_dict[(i, j)] = Edge(
                        source=i,
                        target=j,
                        weight=weight,
                        titleSim=round(t_sim, 3),
                        sharedAuthors=len(shared_authors),
                        reasons=reasons,
                    )

        # Tính bậc (degree) sơ bộ của các đỉnh
        degrees = [0] * n
        for (i, j) in edges_dict:
            degrees[i] += 1
            degrees[j] += 1

        # Bước 2: Đảm bảo không có đỉnh cô lập (nối với láng giềng gần nhất)
        for i in range(n):
            if degrees[i] < 1:
                sims = self.title_sim[i].copy()
                sims[i] = -1.0
                for j in range(n):
                    if i != j and self.nodes[i].topic == self.nodes[j].topic:
                        sims[j] += 0.05
                best_j = int(np.argmax(sims))
                pair = (min(i, best_j), max(i, best_j))
                if pair not in edges_dict:
                    t_sim = float(self.title_sim[i, best_j])
                    edges_dict[pair] = Edge(
                        source=pair[0],
                        target=pair[1],
                        weight=round(max(0.15, t_sim + 0.1), 3),
                        titleSim=round(t_sim, 3),
                        sharedAuthors=0,
                        reasons=[f"Cùng chủ đề ({self.nodes[i].topic})"],
                    )
                    degrees[i] += 1
                    degrees[best_j] += 1

        # Cập nhật bậc kết nối cho từng node
        for i in range(n):
            self.nodes[i].degree = degrees[i]

        self.edges = list(edges_dict.values())

    def build(self) -> Dict[str, List[Dict[str, Any]]]:
        """Thực thi toàn bộ quy trình xây dựng đồ thị."""
        self.load_data()
        keywords_list = self._compute_tfidf_and_keywords()
        self._build_nodes(keywords_list)
        self._build_edges()
        return self.to_dict()

    def to_dict(self) -> Dict[str, List[Dict[str, Any]]]:
        """Xuất toàn bộ đồ thị dưới dạng dictionary."""
        return {
            'nodes': [node.to_dict() for node in self.nodes],
            'edges': [edge.to_dict() for edge in self.edges],
        }

    def save_json(self, json_path: str) -> None:
        """Lưu dữ liệu đồ thị ra file JSON."""
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)


# ==============================================================================
# LỚP XUẤT GIAO DIỆN WEB HTML (HTML EXPORTER)
# ==============================================================================

class HTMLGraphExporter:
    """
    Nhúng dữ liệu đồ thị JSON vào template HTML/CSS/D3.js v7 có sẵn
    để tạo ra ứng dụng web tương tác độc lập.
    """

    DEFAULT_TEMPLATE: str = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Đồ thị Tri thức 100 Bài báo ACL (2023–2025)</title>
<script src="https://d3js.org/d3.v7.min.js"></script>
<style>
  :root {
    --bg: #0b0f19;
    --panel: rgba(17, 24, 39, 0.86);
    --border: rgba(148, 163, 184, 0.18);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-hover: #0ea5e9;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: radial-gradient(circle at 20% 20%, #172038 0%, #0b0f19 65%);
    color: var(--text);
    height: 100vh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  /* Header */
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: rgba(11, 15, 25, 0.88);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    z-index: 20;
    gap: 12px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand-dot {
    width: 12px; height: 12px; border-radius: 50%;
    background: linear-gradient(135deg, #38bdf8, #818cf8);
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.8);
  }
  .brand h1 { font-size: 15px; font-weight: 700; letter-spacing: 0.2px; }
  .brand span { font-size: 12px; color: var(--muted); }
  .stats-bar {
    display: flex; gap: 14px; font-size: 12px; color: var(--muted);
  }
  .stats-bar b { color: var(--text); }

  /* Controls Toolbar */
  .toolbar {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 18px;
    background: rgba(15, 23, 42, 0.78);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    z-index: 15;
    flex-wrap: wrap;
  }
  input[type="text"], select {
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 6px 10px;
    border-radius: 8px;
    font-size: 12.5px;
    outline: none;
    transition: border-color 0.2s, box-shadow 0.2s;
  }
  input[type="text"]:focus, select:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2);
  }
  #searchInput { width: 250px; }
  .btn {
    background: rgba(30, 41, 59, 0.9);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 6px 11px;
    border-radius: 8px;
    font-size: 12px;
    cursor: pointer;
    transition: all 0.2s ease;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .btn:hover { background: rgba(51, 65, 85, 0.95); border-color: rgba(148, 163, 184, 0.4); }
  .btn.active {
    background: rgba(56, 189, 248, 0.2);
    border-color: var(--accent);
    color: #bae6fd;
  }
  .slider-group {
    display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted);
    margin-left: auto;
  }
  input[type="range"] { accent-color: var(--accent); width: 90px; cursor: pointer; }

  /* Main workspace */
  .workspace {
    position: relative;
    flex: 1;
    overflow: hidden;
  }
  svg { width: 100%; height: 100%; cursor: grab; display: block; }
  svg:active { cursor: grabbing; }

  .link {
    stroke-linecap: round;
    transition: opacity 0.35s ease, stroke-width 0.3s ease;
  }
  .node circle {
    cursor: pointer;
    transition: opacity 0.35s ease, stroke-width 0.25s ease, r 0.25s ease;
  }
  .node text {
    font-size: 10px;
    fill: #e2e8f0;
    pointer-events: none;
    text-shadow: 0 1px 4px rgba(0,0,0,0.9);
    transition: opacity 0.35s ease;
  }

  /* Legend */
  .legend {
    position: absolute;
    left: 16px;
    bottom: 16px;
    background: var(--panel);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 14px;
    font-size: 11.5px;
    z-index: 10;
    max-width: 240px;
  }
  .legend-title { font-weight: 600; margin-bottom: 6px; color: #cbd5e1; }
  .legend-item {
    display: flex; align-items: center; gap: 8px; margin-bottom: 4px; cursor: pointer;
    padding: 2px 4px; border-radius: 4px; transition: background 0.15s;
  }
  .legend-item:hover { background: rgba(255,255,255,0.06); }
  .legend-dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
  .legend-count { margin-left: auto; color: var(--muted); font-size: 11px; }

  /* Search results dropdown */
  #searchResults {
    position: absolute;
    top: 10px; left: 16px;
    width: 340px;
    max-height: 290px;
    overflow-y: auto;
    background: var(--panel);
    backdrop-filter: blur(14px);
    border: 1px solid var(--border);
    border-radius: 10px;
    z-index: 18;
    display: none;
    box-shadow: 0 12px 30px rgba(0,0,0,0.5);
  }
  .res-item {
    padding: 8px 12px;
    border-bottom: 1px solid rgba(148,163,184,0.1);
    cursor: pointer;
    transition: background 0.15s;
  }
  .res-item:hover { background: rgba(56, 189, 248, 0.14); }
  .res-title { font-size: 12px; font-weight: 600; color: var(--text); margin-bottom: 2px; }
  .res-meta { font-size: 11px; color: var(--muted); }

  /* Detail Drawer */
  #drawer {
    position: absolute;
    top: 0; right: 0;
    width: 380px;
    max-width: 92vw;
    height: 100%;
    background: rgba(15, 23, 42, 0.94);
    backdrop-filter: blur(16px);
    border-left: 1px solid var(--border);
    transform: translateX(100%);
    transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1);
    z-index: 25;
    display: flex;
    flex-direction: column;
    box-shadow: -10px 0 30px rgba(0,0,0,0.5);
  }
  #drawer.open { transform: translateX(0); }
  .drawer-header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 14px 18px;
    border-bottom: 1px solid var(--border);
  }
  .drawer-body {
    padding: 16px 18px;
    overflow-y: auto;
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .badge {
    display: inline-block;
    padding: 3px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
  }
  .paper-title { font-size: 15px; line-height: 1.45; font-weight: 700; color: #f8fafc; }
  .section-label {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px;
    color: var(--muted); margin-bottom: 6px; font-weight: 600;
  }
  .author-chips, .kw-chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip {
    background: rgba(30, 41, 59, 0.9);
    border: 1px solid var(--border);
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 11.5px;
    cursor: pointer;
    transition: all 0.15s;
  }
  .chip:hover { border-color: var(--accent); color: #bae6fd; }
  .link-btns { display: flex; gap: 8px; }
  .link-btn {
    flex: 1; text-align: center; text-decoration: none;
    padding: 8px 10px; border-radius: 8px; font-size: 12px; font-weight: 600;
    transition: opacity 0.2s;
  }
  .link-btn:hover { opacity: 0.9; }
  .btn-acl { background: #0284c7; color: #fff; }
  .btn-pdf { background: #334155; color: #f1f5f9; border: 1px solid var(--border); }
  .related-card {
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    cursor: pointer;
    transition: border-color 0.2s, transform 0.15s;
    margin-bottom: 6px;
  }
  .related-card:hover { border-color: var(--accent); transform: translateX(2px); }
  .related-title { font-size: 12px; font-weight: 600; margin-bottom: 3px; }
  .related-reason { font-size: 11px; color: #7dd3fc; }

  /* Tooltip */
  #tooltip {
    position: absolute;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.95);
    border: 1px solid rgba(56, 189, 248, 0.4);
    border-radius: 8px;
    padding: 8px 11px;
    font-size: 11.5px;
    max-width: 280px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    opacity: 0;
    transition: opacity 0.15s;
    z-index: 30;
  }
</style>
</head>
<body>

<header>
  <div class="brand">
    <div class="brand-dot"></div>
    <div>
      <h1>Tìm Kiếm Và Khám Phá Bài Báo Khoa Học Dựa Trên Đồ Thị - Đỗ Mạnh Hoàng - 25c02032</h1>
      <span>Sinh Từ Metadata Ví du: verified_100_neurips_acl_2023_2025.csv</span>
    </div>
  </div>
  <div class="stats-bar">
    <span>Hiển thị: <b id="statNodes">100</b>/100 bài báo</span>
    <span>Cạnh: <b id="statEdges">195</b></span>
    <span>Bậc TB: <b id="statDeg">3.90</b></span>
  </div>
</header>

<div class="toolbar">
  <input type="text" id="searchInput" placeholder="🔍 Tìm tên bài báo, tác giả, từ khóa..." />
  <select id="topicFilter">
    <option value="ALL">Tất cả chủ đề</option>
  </select>
  <select id="yearFilter">
    <option value="ALL">Tất cả năm (2023–2025)</option>
    <option value="2025">2025</option>
    <option value="2024">2024</option>
    <option value="2023">2023</option>
  </select>
  <button class="btn active" id="layoutForce" title="Bố cục lực tự nhiên">⚡ Force</button>
  <button class="btn" id="layoutCluster" title="Phân cụm theo chủ đề">🧩 Cụm chủ đề</button>
  <button class="btn" id="layoutRadial" title="Vòng tròn theo năm">🎯 Timeline tròn</button>
  <button class="btn" id="resetBtn" title="Đặt lại bộ lọc & góc nhìn">↺ Đặt lại</button>
  <div class="slider-group">
    <span>Ngưỡng cạnh:</span>
    <input type="range" id="weightSlider" min="0.1" max="0.9" step="0.05" value="0.1">
    <b id="weightVal">0.10</b>
  </div>
</div>

<div class="workspace">
  <svg id="graphSvg"></svg>

  <div id="searchResults"></div>

  <div class="legend" id="legendBox">
    <div class="legend-title">Chủ đề nghiên cứu (Click để lọc)</div>
  </div>

  <div id="tooltip"></div>

  <aside id="drawer">
    <div class="drawer-header">
      <span id="drawerBadge" class="badge">Chủ đề</span>
      <button class="btn" id="closeDrawer">✕ Đóng</button>
    </div>
    <div class="drawer-body" id="drawerContent"></div>
  </aside>
</div>

<script>
const RAW_DATA = __GRAPH_DATA_PLACEHOLDER__;

const TOPIC_COLORS = {
  'LLMs & Reasoning': '#38bdf8',
  'Theory & ML Foundations': '#a78bfa',
  'NLP & Generation': '#34d399',
  'RL, Agents & Graph': '#fbbf24',
  'Multimodal & Vision': '#f472b6',
  'Safety & Robustness': '#fb7185'
};

let nodes = RAW_DATA.nodes.map(d => ({ ...d }));
let links = RAW_DATA.edges.map(d => ({ ...d }));
let selectedNodeId = null;
let currentLayout = 'force';

const svg = d3.select('#graphSvg');
const container = svg.append('g');
const tooltip = d3.select('#tooltip');

// Zoom & Pan
const zoom = d3.zoom()
  .scaleExtent([0.25, 4])
  .on('zoom', (event) => {
    container.attr('transform', event.transform);
  });
svg.call(zoom);

let width = window.innerWidth;
let height = window.innerHeight - 105;

// Build Legend
const topicCounts = {};
nodes.forEach(n => { topicCounts[n.topic] = (topicCounts[n.topic] || 0) + 1; });

const topicFilter = document.getElementById('topicFilter');
const legendBox = document.getElementById('legendBox');

Object.keys(TOPIC_COLORS).forEach(topic => {
  const count = topicCounts[topic] || 0;
  const opt = document.createElement('option');
  opt.value = topic;
  opt.textContent = `${topic} (${count})`;
  topicFilter.appendChild(opt);

  const item = document.createElement('div');
  item.className = 'legend-item';
  item.innerHTML = `<span class="legend-dot" style="background:${TOPIC_COLORS[topic]}"></span>
                    <span>${topic}</span>
                    <span class="legend-count">${count}</span>`;
  item.onclick = () => {
    topicFilter.value = topicFilter.value === topic ? 'ALL' : topic;
    applyFilters();
  };
  legendBox.appendChild(item);
});

// Degree scale for node radius
const radiusScale = d3.scaleSqrt()
  .domain([1, d3.max(nodes, d => d.degree) || 10])
  .range([6.5, 19]);

// Link & Node layers
const linkGroup = container.append('g').attr('class', 'links');
const nodeGroup = container.append('g').attr('class', 'nodes');

let linkElements = linkGroup.selectAll('line')
  .data(links)
  .join('line')
  .attr('class', 'link')
  .attr('stroke', '#64748b')
  .attr('stroke-opacity', 0.42)
  .attr('stroke-width', d => Math.max(1, d.weight * 3.8))
  .on('mouseover', (event, d) => {
    tooltip.style('opacity', 1)
      .html(`<b>Trọng số:</b> ${d.weight}<br><b>Cơ sở:</b> ${d.reasons.join(', ')}`);
  })
  .on('mousemove', (event) => {
    tooltip.style('left', (event.pageX + 12) + 'px')
           .style('top', (event.pageY - 60) + 'px');
  })
  .on('mouseout', () => tooltip.style('opacity', 0));

let nodeElements = nodeGroup.selectAll('g')
  .data(nodes, d => d.id)
  .join('g')
  .attr('class', 'node')
  .call(d3.drag()
    .on('start', dragStarted)
    .on('drag', dragged)
    .on('end', dragEnded))
  .on('click', (event, d) => {
    event.stopPropagation();
    selectNode(d, true);
  })
  .on('mouseover', (event, d) => {
    tooltip.style('opacity', 1)
      .html(`<b>${d.title}</b><br><span style="color:#94a3b8">${d.conf} ${d.year} • ${d.topic} • ${d.degree} liên kết</span>`);
  })
  .on('mousemove', (event) => {
    tooltip.style('left', (event.pageX + 14) + 'px')
           .style('top', (event.pageY - 70) + 'px');
  })
  .on('mouseout', () => tooltip.style('opacity', 0));

nodeElements.append('circle')
  .attr('r', d => radiusScale(d.degree))
  .attr('fill', d => TOPIC_COLORS[d.topic] || '#38bdf8')
  .attr('stroke', '#0b0f19')
  .attr('stroke-width', 1.8);

nodeElements.append('text')
  .attr('dy', d => radiusScale(d.degree) + 11)
  .attr('text-anchor', 'middle')
  .text(d => d.title.length > 26 ? d.title.slice(0, 26) + '…' : d.title)
  .style('opacity', d => d.degree >= 6 ? 0.85 : 0);

// Simulation
const simulation = d3.forceSimulation(nodes)
  .force('link', d3.forceLink(links).id(d => d.id).distance(d => 115 - d.weight * 45).strength(d => Math.min(0.85, d.weight * 0.7)))
  .force('charge', d3.forceManyBody().strength(-210))
  .force('center', d3.forceCenter(width / 2, height / 2))
  .force('collision', d3.forceCollide().radius(d => radiusScale(d.degree) + 8))
  .on('tick', ticked);

function ticked() {
  linkElements
    .attr('x1', d => d.source.x)
    .attr('y1', d => d.source.y)
    .attr('x2', d => d.target.x)
    .attr('y2', d => d.target.y);
  nodeElements
    .attr('transform', d => `translate(${d.x},${d.y})`);
}

function dragStarted(event, d) {
  if (!event.active) simulation.alphaTarget(0.3).restart();
  d.fx = d.x; d.fy = d.y;
}
function dragged(event, d) { d.fx = event.x; d.fy = event.y; }
function dragEnded(event, d) {
  if (!event.active) simulation.alphaTarget(0);
  d.fx = null; d.fy = null;
}

// Layouts
function setLayout(mode) {
  currentLayout = mode;
  document.querySelectorAll('#layoutForce, #layoutCluster, #layoutRadial').forEach(b => b.classList.remove('active'));
  if (mode === 'force') {
    document.getElementById('layoutForce').classList.add('active');
    simulation
      .force('x', null)
      .force('y', null)
      .force('center', d3.forceCenter(width / 2, height / 2))
      .force('charge', d3.forceManyBody().strength(-210))
      .alpha(0.9).restart();
  } else if (mode === 'cluster') {
    document.getElementById('layoutCluster').classList.add('active');
    const topics = Object.keys(TOPIC_COLORS);
    const cols = 3;
    const centers = {};
    topics.forEach((t, i) => {
      const col = i % cols;
      const row = Math.floor(i / cols);
      centers[t] = {
        x: width * (0.22 + col * 0.28),
        y: height * (0.30 + row * 0.42)
      };
    });
    simulation
      .force('center', null)
      .force('charge', d3.forceManyBody().strength(-95))
      .force('x', d3.forceX(d => centers[d.topic].x).strength(0.32))
      .force('y', d3.forceY(d => centers[d.topic].y).strength(0.32))
      .alpha(0.95).restart();
  } else if (mode === 'radial') {
    document.getElementById('layoutRadial').classList.add('active');
    const yearRadii = { 2025: 130, 2024: 245, 2023: 350 };
    simulation
      .force('center', null)
      .force('charge', d3.forceManyBody().strength(-70))
      .force('x', d3.forceX(d => width / 2 + Math.cos(d.id * 0.62) * (yearRadii[d.year] || 220)).strength(0.35))
      .force('y', d3.forceY(d => height / 2 + Math.sin(d.id * 0.62) * (yearRadii[d.year] || 220)).strength(0.35))
      .alpha(0.95).restart();
  }
}

document.getElementById('layoutForce').onclick = () => setLayout('force');
document.getElementById('layoutCluster').onclick = () => setLayout('cluster');
document.getElementById('layoutRadial').onclick = () => setLayout('radial');

// Select Node & Open Drawer
function selectNode(d, focusCamera = false) {
  selectedNodeId = d.id;
  const neighborIds = new Set([d.id]);
  const related = [];

  links.forEach(l => {
    const s = l.source.id !== undefined ? l.source.id : l.source;
    const t = l.target.id !== undefined ? l.target.id : l.target;
    if (s === d.id) {
      neighborIds.add(t);
      related.push({ node: nodes.find(n => n.id === t), link: l });
    } else if (t === d.id) {
      neighborIds.add(s);
      related.push({ node: nodes.find(n => n.id === s), link: l });
    }
  });
  related.sort((a, b) => b.link.weight - a.link.weight);

  // Highlight nodes & links
  nodeElements.select('circle')
    .style('opacity', n => neighborIds.has(n.id) ? 1 : 0.14)
    .attr('stroke', n => n.id === d.id ? '#ffffff' : '#0b0f19')
    .attr('stroke-width', n => n.id === d.id ? 3.5 : 1.5);

  nodeElements.select('text')
    .style('opacity', n => neighborIds.has(n.id) ? 0.95 : 0);

  linkElements
    .style('stroke', l => {
      const s = l.source.id !== undefined ? l.source.id : l.source;
      const t = l.target.id !== undefined ? l.target.id : l.target;
      return (s === d.id || t === d.id) ? '#38bdf8' : '#475569';
    })
    .style('stroke-opacity', l => {
      const s = l.source.id !== undefined ? l.source.id : l.source;
      const t = l.target.id !== undefined ? l.target.id : l.target;
      return (s === d.id || t === d.id) ? 0.95 : 0.06;
    });

  if (focusCamera) {
    const scale = 1.65;
    const tx = width / 2 - d.x * scale - 100;
    const ty = height / 2 - d.y * scale;
    svg.transition().duration(750).call(
      zoom.transform,
      d3.zoomIdentity.translate(tx, ty).scale(scale)
    );
  }

  // Populate Drawer
  const badge = document.getElementById('drawerBadge');
  badge.textContent = d.topic;
  badge.style.background = `${TOPIC_COLORS[d.topic]}28`;
  badge.style.color = TOPIC_COLORS[d.topic];
  badge.style.border = `1px solid ${TOPIC_COLORS[d.topic]}`;

  const authorsArr = d.authors ? d.authors.split(',').map(a => a.trim()).filter(Boolean) : [];
  const authorHtml = authorsArr.map(a => `<span class="chip" onclick="quickSearch('${a.replace(/'/g, "\'")}')">${a}</span>`).join('');
  const kwHtml = (d.kws || []).map(k => `<span class="chip" onclick="quickSearch('${k.replace(/'/g, "\'")}')">#${k}</span>`).join('');

  const relatedHtml = related.slice(0, 12).map(item => `
    <div class="related-card" onclick="selectById(${item.node.id})">
      <div class="related-title">${item.node.title}</div>
      <div class="related-reason">${item.link.reasons.join(' • ')} (w=${item.link.weight})</div>
    </div>
  `).join('') || '<div style="font-size:12px;color:#94a3b8">Chưa có liên kết trong ngưỡng hiện tại.</div>';

  document.getElementById('drawerContent').innerHTML = `
    <div class="paper-title">${d.title}</div>
    <div style="font-size:12px;color:#94a3b8">Hội nghị: <b style="color:#e2e8f0">${d.conf} ${d.year}</b> • PDF: <b style="color:#e2e8f0">${d.sizeKb.toFixed(1)} KB</b> • Liên kết: <b style="color:#e2e8f0">${d.degree}</b></div>
    <div class="link-btns">
      <a class="link-btn btn-acl" href="${d.url}" target="_blank" rel="noopener">↗ ACL Anthology</a>
      <a class="link-btn btn-pdf" href="${d.pdf}" target="_blank" rel="noopener">⬇ Tải PDF gốc</a>
    </div>
    <div>
      <div class="section-label">Tác giả (${authorsArr.length}) — Click để lọc</div>
      <div class="author-chips">${authorHtml || '<span style="font-size:12px;color:#64748b">Không có thông tin</span>'}</div>
    </div>
    <div>
      <div class="section-label">Từ khóa nổi bật (TF-IDF)</div>
      <div class="kw-chips">${kwHtml}</div>
    </div>
    <div>
      <div class="section-label">Bài báo liên quan (${related.length})</div>
      ${relatedHtml}
    </div>
  `;
  document.getElementById('drawer').classList.add('open');
}

window.selectById = (id) => {
  const n = nodes.find(x => x.id === id);
  if (n) selectNode(n, true);
};

window.quickSearch = (term) => {
  document.getElementById('searchInput').value = term;
  applyFilters();
};

function clearSelection() {
  selectedNodeId = null;
  document.getElementById('drawer').classList.remove('open');
  applyFilters();
}

document.getElementById('closeDrawer').onclick = clearSelection;
svg.on('click', () => {
  if (selectedNodeId !== null) clearSelection();
});

// Filtering & Search
function applyFilters() {
  const q = document.getElementById('searchInput').value.trim().toLowerCase();
  const topic = document.getElementById('topicFilter').value;
  const year = document.getElementById('yearFilter').value;
  const minWeight = parseFloat(document.getElementById('weightSlider').value);
  document.getElementById('weightVal').textContent = minWeight.toFixed(2);

  const visibleIds = new Set();
  const matchedList = [];

  nodes.forEach(n => {
    const matchTopic = topic === 'ALL' || n.topic === topic;
    const matchYear = year === 'ALL' || String(n.year) === year;
    const hay = `${n.title} ${n.authors} ${(n.kws || []).join(' ')} ${n.topic}`.toLowerCase();
    const matchQ = !q || hay.includes(q);
    if (matchTopic && matchYear && matchQ) {
      visibleIds.add(n.id);
      if (q) matchedList.push(n);
    }
  });

  nodeElements.select('circle')
    .style('opacity', n => visibleIds.has(n.id) ? 1 : 0.1)
    .attr('stroke', n => n.id === selectedNodeId ? '#fff' : '#0b0f19')
    .attr('stroke-width', n => n.id === selectedNodeId ? 3.5 : 1.6);

  nodeElements.select('text')
    .style('opacity', n => visibleIds.has(n.id) && (q || n.degree >= 6) ? 0.9 : 0);

  let visibleEdges = 0;
  linkElements
    .style('stroke', '#64748b')
    .style('stroke-opacity', l => {
      const s = l.source.id !== undefined ? l.source.id : l.source;
      const t = l.target.id !== undefined ? l.target.id : l.target;
      const ok = l.weight >= minWeight && visibleIds.has(s) && visibleIds.has(t);
      if (ok) visibleEdges++;
      return ok ? 0.48 : 0.03;
    });

  document.getElementById('statNodes').textContent = visibleIds.size;
  document.getElementById('statEdges').textContent = visibleEdges;
  const avgDeg = visibleIds.size ? ((visibleEdges * 2) / visibleIds.size).toFixed(2) : '0.00';
  document.getElementById('statDeg').textContent = avgDeg;

  const resBox = document.getElementById('searchResults');
  if (q && matchedList.length > 0) {
    resBox.style.display = 'block';
    resBox.innerHTML = matchedList.slice(0, 15).map(n => `
      <div class="res-item" onclick="selectById(${n.id}); document.getElementById('searchResults').style.display='none';">
        <div class="res-title">${n.title}</div>
        <div class="res-meta">${n.conf} ${n.year} • ${n.topic}</div>
      </div>
    `).join('');
  } else {
    resBox.style.display = 'none';
  }
}

document.getElementById('searchInput').addEventListener('input', applyFilters);
document.getElementById('topicFilter').addEventListener('change', applyFilters);
document.getElementById('yearFilter').addEventListener('change', applyFilters);
document.getElementById('weightSlider').addEventListener('input', applyFilters);

document.getElementById('resetBtn').onclick = () => {
  document.getElementById('searchInput').value = '';
  document.getElementById('topicFilter').value = 'ALL';
  document.getElementById('yearFilter').value = 'ALL';
  document.getElementById('weightSlider').value = 0.1;
  document.getElementById('searchResults').style.display = 'none';
  clearSelection();
  setLayout('force');
  svg.transition().duration(650).call(zoom.transform, d3.zoomIdentity);
};

window.addEventListener('resize', () => {
  width = window.innerWidth;
  height = window.innerHeight - 105;
  setLayout(currentLayout);
});
</script>
</body>
</html>
"""

    def __init__(self, template_html: Optional[str] = None) -> None:
        """
        Khởi tạo HTMLGraphExporter.

        Args:
            template_html: Chuỗi HTML mẫu tùy chỉnh (có chứa __GRAPH_DATA_PLACEHOLDER__).
                           Nếu để None, sẽ sử dụng template D3.js v7 mặc định.
        """
        self.template_html = template_html if template_html is not None else self.DEFAULT_TEMPLATE

    def export(self, graph_data: Dict[str, Any], output_path: str) -> float:
        """
        Xuất file HTML hoàn chỉnh đã nhúng dữ liệu đồ thị.

        Args:
            graph_data: Dictionary chứa 'nodes' và 'edges'.
            output_path: Đường dẫn file HTML đầu ra.

        Returns:
            Dung lượng file HTML (KB).
        """
        data_json_str = json.dumps(graph_data, ensure_ascii=False)
        final_html = self.template_html.replace('__GRAPH_DATA_PLACEHOLDER__', data_json_str)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(final_html)
        return round(len(final_html.encode('utf-8')) / 1024, 1)


# ==============================================================================
# LỚP ĐIỀU PHỐI ỨNG DỤNG (APPLICATION CONTROLLER)
# ==============================================================================

class KnowledgeGraphApp:
    """
    Lớp điều phối chính kết nối quá trình đọc dữ liệu, dựng đồ thị,
    xuất JSON và tự động sinh giao diện web HTML tương tác.
    """

    def __init__(
        self,
        csv_path: str = 'verified_100_neurips_acl_2023_2025.csv',
        json_path: str = 'graph_data.json',
        html_path: str = 'acl_knowledge_graph_100_papers.html',
    ) -> None:
        self.csv_path = csv_path
        self.json_path = json_path
        self.html_path = html_path
        self.builder = GraphBuilder(csv_path=csv_path)
        self.exporter = HTMLGraphExporter()

    def run(self, export_html: bool = True) -> None:
        """
        Thực thi toàn bộ pipeline.

        Args:
            export_html: Nếu True (mặc định), tự động sinh file HTML tương tác.
        """
        print(f"[1/3] Đang đọc và xây dựng đồ thị từ: {self.csv_path} ...")
        graph_data = self.builder.build()
        print(f"      -> Hoàn tất: {len(self.builder.nodes)} đỉnh (nodes), "
              f"{len(self.builder.edges)} cạnh (edges).")
        print("      -> Phân bố chủ đề:", self.builder.df['topic'].value_counts().to_dict())
        print("      -> Phân bố theo năm:", self.builder.df['year'].value_counts().to_dict())

        print(f"[2/3] Đang lưu dữ liệu đồ thị ra: {self.json_path} ...")
        self.builder.save_json(self.json_path)

        if export_html:
            print(f"[3/3] Đang xuất ứng dụng web tương tác ra: {self.html_path} ...")
            size_kb = self.exporter.export(graph_data, self.html_path)
            print(f"      -> Xuất thành công {self.html_path} ({size_kb} KB)")
        else:
            print("[3/3] Bỏ qua bước xuất HTML (export_html=False).")


if __name__ == '__main__':
    # Khởi chạy ứng dụng xây dựng đồ thị tri thức và xuất file HTML hoàn chỉnh
    app = KnowledgeGraphApp(
        csv_path='verified_100_neurips_acl_2023_2025.csv',
        json_path='graph_data.json',
        html_path='acl_knowledge_graph_100_papers.html',
    )
    app.run(export_html=True)