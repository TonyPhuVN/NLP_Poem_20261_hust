import os

# 1. Cấu hình JAVA_HOME vào thư mục Eclipse Adoptium
java_path = r"C:\Program Files\Eclipse Adoptium\jdk-17.0.21.9-hotspot"
if not os.path.exists(java_path):
    parent_dir = r"C:\Program Files\Eclipse Adoptium"
    subfolders = [f.path for f in os.scandir(parent_dir) if f.is_dir()]
    if subfolders:
        java_path = subfolders[0]

os.environ["JAVA_HOME"] = java_path
os.environ["PATH"] = (
    os.path.join(java_path, "bin") + os.pathsep +
    os.path.join(java_path, "bin", "server") + os.pathsep +
    os.environ.get("PATH", "")
)

import py_vncorenlp

# 2. ĐẶT save_dir TẠI ĐƯỜNG DẪN KHÔNG CÓ DẤU CÁCH TRÊN Ổ D:
save_dir = r"D:\vncorenlp_model"

# 3. Khởi tạo VnCoreNLP cho cả Tách từ (wseg), POS Tagging (pos) và NER (ner)
model = py_vncorenlp.VnCoreNLP(annotators=["wseg", "pos", "ner"], save_dir=save_dir)

# 4. Văn bản kiểm thử và in kết quả
text = "Tối ngày 7/11, cảnh sát đã vây ráp và bắt giữ thành công Hồ Văn Tình, phạm nhân cuối cùng trốn khỏi Trại giam A2 tại tỉnh Khánh Hòa. Ngay sau đó, cơ quan điều tra thuộc Bộ Công an đã di lý đối tượng về cơ sở tạm giam để tiếp tục xử lý nghiêm theo quy định."
output = model.annotate_text(text)

print(f"\n{'Index':<6} | {'Word (Đã tách từ)':<25} | {'POS Tag':<10} | {'NER Label':<10}")
print("-" * 60)

for sent_id, sentence in output.items():
    for word_info in sentence:
        idx = word_info['index']
        word = word_info['wordForm']
        pos = word_info['posTag']
        ner = word_info['nerLabel']
        print(f"{idx:<6} | {word:<25} | {pos:<10} | {ner:<10}")