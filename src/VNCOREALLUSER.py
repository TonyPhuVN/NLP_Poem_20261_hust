import os
import glob
import shutil
import platform
import urllib.request
from pathlib import Path

# ==============================================================================
# BƯỚC 1: TỰ ĐỘNG TÌM HOẶC CÀI ĐẶT JAVA_HOME TRÊN MỌI MÁY (WINDOWS / MAC / LINUX)
# ==============================================================================
def setup_java_environment():
    # 1. Kiểm tra nếu biến môi trường JAVA_HOME đã có sẵn và hợp lệ
    java_home = os.environ.get("JAVA_HOME")
    if java_home and os.path.exists(java_home):
        return java_home

    # 2. Thử tìm thông qua lệnh 'java' trong PATH hệ thống
    java_exec = shutil.which("java")
    if java_exec:
        real_java = os.path.realpath(java_exec)
        # Đường dẫn chuẩn: <JAVA_HOME>/bin/java -> lấy thư mục cha 2 cấp
        candidate = str(Path(real_java).resolve().parent.parent)
        if os.path.exists(os.path.join(candidate, "bin")):
            return candidate

    # 3. Quét các thư mục cài đặt Java phổ biến trên Windows / Linux / macOS
    search_patterns = [
        r"C:\Program Files\Eclipse Adoptium\jdk-*",
        r"C:\Program Files\Java\jdk*",
        r"C:\Program Files\Microsoft\jdk-*",
        "/usr/lib/jvm/java-*",
        "/Library/Java/JavaVirtualMachines/*.jdk/Contents/Home",
        str(Path.home() / ".jdk" / "jdk-*"),
    ]
    for pattern in search_patterns:
        matches = sorted(glob.glob(pattern), reverse=True)
        if matches:
            return matches[0]

    # 4. Phương án tự động tải nếu máy hoàn toàn chưa có Java
    try:
        import jdk
        print("Máy chưa có Java. Đang tự động tải OpenJDK 17...")
        return jdk.install("17")
    except ImportError:
        raise RuntimeError(
            "Không tìm thấy Java JDK trên máy! Hãy cài đặt JDK hoặc chạy lệnh: pip install install-jdk"
        )

# Thiết lập đường dẫn Java
java_path = setup_java_environment().rstrip("\\/")
print("Đang sử dụng JAVA_HOME tại:", java_path)

os.environ["JAVA_HOME"] = java_path
os.environ["PATH"] = (
    os.path.join(java_path, "bin") + os.pathsep +
    os.path.join(java_path, "bin", "server") + os.pathsep +
    os.environ.get("PATH", "")
)

import py_vncorenlp

# ==============================================================================
# BƯỚC 2: TỰ ĐỘNG CHỌN THƯ MỤC LƯU MODEL KHÔNG CHỨA DẤU CÁCH & TỰ TẢI NẾU THIẾU
# ==============================================================================
def get_safe_model_dir():
    candidates = []

    # 1. Thư mục hiện tại (nếu đường dẫn không chứa dấu cách)
    local_dir = os.path.abspath("./vncorenlp_model")
    if " " not in local_dir:
        candidates.append(local_dir)

    # 2. Thư mục gốc ổ đĩa Windows (ưu tiên D:\vncorenlp_model hoặc C:\vncorenlp_model)
    if platform.system() == "Windows":
        drive = os.path.splitdrive(os.getcwd())[0] or "D:"
        candidates.append(os.path.join(drive + os.sep, "vncorenlp_model"))
        if drive.upper() != "C:":
            candidates.append(r"C:\vncorenlp_model")

    # 3. Thư mục người dùng (Home directory)
    home_dir = str(Path.home() / "vncorenlp_model")
    if " " not in home_dir:
        candidates.append(home_dir)

    if platform.system() != "Windows":
        candidates.append("/tmp/vncorenlp_model")

    # Ưu tiên thư mục ĐÃ TỒN TẠI VÀ CÓ SẴN file VnCoreNLP
    for path in candidates:
        jar_path = os.path.join(path, "VnCoreNLP-1.2.jar")
        if os.path.exists(jar_path):
            return path

    # Nếu chưa có thư mục nào có sẵn model, chọn thư mục an toàn đầu tiên không chứa dấu cách
    for path in candidates:
        if " " not in path:
            return path

    return r"D:\vncorenlp_model" if platform.system() == "Windows" else "/tmp/vncorenlp_model"

def ensure_vncorenlp_downloaded(save_dir):
    os.makedirs(save_dir, exist_ok=True)
    jar_file = os.path.join(save_dir, "VnCoreNLP-1.2.jar")
    models_dir = os.path.join(save_dir, "models")

    # Nếu model đã tồn tại đầy đủ thì không cần tải lại
    if os.path.exists(jar_file) and os.path.exists(models_dir):
        return

    print(f"Đang tự động tải mô hình VnCoreNLP về '{save_dir}'...")
    py_vncorenlp.download_model(save_dir=save_dir)

# Lấy đường dẫn model an toàn và đảm bảo file đã đầy đủ
save_dir = get_safe_model_dir()
ensure_vncorenlp_downloaded(save_dir)
print("Thư mục model VnCoreNLP đang dùng:", save_dir)

# ==============================================================================
# BƯỚC 3: KHỞI TẠO PIPELINE VÀ CHẠY THỰC NGHIỆM VĂN BẢN
# ==============================================================================
current_working_dir = os.getcwd()
model = py_vncorenlp.VnCoreNLP(annotators=["wseg", "pos", "ner"], save_dir=save_dir)
os.chdir(current_working_dir) # Khôi phục thư mục làm việc ban đầu

# Văn bản kiểm thử của bạn
text = "Tối ngày 7/11, cảnh sát đã vây ráp và bắt giữ thành công Hồ Văn Tình, phạm nhân cuối cùng trốn khỏi Trại giam A2 tại tỉnh Khánh Hòa. Ngay sau đó, cơ quan điều tra thuộc Bộ Công an đã di lý đối tượng về cơ sở tạm giam để tiếp tục xử lý nghiêm theo quy định."
output = model.annotate_text(text)

# In kết quả dạng bảng chuẩn
print(f"\n{'Index':<6} | {'Word (Đã tách từ)':<25} | {'POS Tag':<10} | {'NER Label':<10}")
print("-" * 60)

for sent_id, sentence in output.items():
    for word_info in sentence:
        idx = word_info['index']
        word = word_info['wordForm']
        pos = word_info['posTag']
        ner = word_info['nerLabel']
        print(f"{idx:<6} | {word:<25} | {pos:<10} | {ner:<10}")
