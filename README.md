| Thông tin | Chi tiết |
| :--- | :--- |
| **Học Viên** | Đỗ Mạnh Hoàng |
| **MSHV** | 25c02032 |
| **Lớp** | K35 - Ngành Khoa Học Tích Hợp |
| **Đại học** | Đại học Khoa Học Tự Nhiên - Đại học Quốc Gia thành phố Hồ Chí Minh |

# Tổng Quan
Xây dựng một website tương tác hỗ trợ tìm kiếm, trực quan hóa và khám phá mối quan hệ giữa các bài báo khoa học thông qua cấu trúc đồ thị (Graph-based Scientific Paper Exploration).

# Cài Đặt Môi Trường
```bash
pip install requests pandas beautifulsoup4 lxm
```

# Crawl Dữ Liệu Từ Internet
```bash
python GenAI_Crawl_Paper.py
```

# Generate site chứa knowledge graph và knowledge graph JSON từ tập tin metadata (được sinh ra từ GenAI_Crawl_Paper.py)
```bash
python GenAI_Build_Knowledge_Graph.py
```
