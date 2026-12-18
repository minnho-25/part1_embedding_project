# PHẦN I - VECTOR EMBEDDING TÊN NGƯỜI

## 1. Nội dung yêu cầu
- Giới thiệu vector embedding.
- Dùng công cụ embedding trực tuyến để chuyển tên của mình thành vector.
- Chọn ngẫu nhiên 3 tên người khác và chuyển thành vector bằng cùng model.
- Tính cosine similarity.
- Trực quan hóa trong không gian 2D và 3D bằng PCA hoặc t-SNE.
- Xác định người gần với mình nhất theo cosine similarity.

## 2. Tạo vector bằng Taubyte
1. Mở https://taubyte.com/tools/embedder
2. Chọn model `all-MiniLM-L6-v2` (theo hình minh họa trong đề; vector 384 chiều).
3. Nhập tên đầy đủ có dấu, chọn Generate Embedding.
4. Chọn Copy Array để sao chép toàn bộ 384 số.
5. Làm tương tự với 3 tên người khác. Giữ nguyên model, không thay đổi model giữa các lần tạo.
6. Không lấy vector rút gọn hiển thị trong ảnh; cần toàn bộ mảng số.

Trang công cụ hiện ghi rằng mô hình được tải từ Hugging Face và chạy trực tiếp trong trình duyệt; văn bản nhập không gửi tới máy chủ Taubyte.

## 3. Chuẩn bị dữ liệu
- Sao chép `embeddings_template.json` thành `embeddings.json`.
- Thay 4 tên mẫu bằng tên thật.
- Dán từng mảng 384 số vào trường `vector` tương ứng.
- Để người làm bài có `role: "me"`, 3 người còn lại có `role: "other"`.
- Không trộn vector tạo từ các model khác nhau.

## 4. Cài thư viện và chạy
Trong Terminal tại thư mục này:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-part1.txt
python part1_embedding_analysis.py
```

## 5. Kết quả sinh ra
- `cosine_similarity_matrix.csv`: ma trận cosine similarity 4x4.
- `pca_2d.png`: hình chiếu PCA 2 chiều.
- `pca_3d.png`: hình chiếu PCA 3 chiều.
- `part1_results.txt`: bảng điểm tương đồng và tên gần nhất.

## 6. Lưu ý phương pháp
- Cosine similarity được tính trên vector embedding gốc đầy đủ 384 chiều.
- PCA chỉ để trực quan hóa; kết quả gần nhất phải căn cứ vào cosine similarity trên vector gốc, không kết luận chỉ dựa vào khoảng cách nhìn thấy trên biểu đồ.
- Bốn tên là tập mẫu rất nhỏ; kết quả phản ánh mức tương đồng của biểu diễn embedding của các chuỗi tên, không chứng minh quan hệ, tính cách hoặc mức độ giống nhau thực tế giữa những người đó.
