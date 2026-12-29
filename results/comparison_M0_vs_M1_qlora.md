# Báo cáo so sánh đánh giá PhoGPT-Poetry (P8)

## 1. Bảng chỉ số định lượng

| Phiên bản | Test Loss ↓ | Perplexity ↓ | Distinct-1 ↑ | Distinct-2 ↑ | Lặp 3-gram ↓ | Lặp dòng ↓ | Số dòng TB | Trùng dòng Train ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M0_baseline** | 3.5501 | 34.82 | 0.3278 | 0.8639 | 0.0029 | 0.0000 | 3.84 | 0.0000 |
| **M1_qlora** | 3.2272 | 25.21 | 0.4886 | 0.9219 | 0.0000 | 0.0000 | 3.65 | 0.0000 |

## 2. So sánh mẫu sinh thơ trực quan (Human Evaluation)

### Mẫu 1 (`t01` — Dạng `A`)
```text
### Câu hỏi: Mùa thu

### Trả lời:
```
**M0_baseline:**
```text
Mùa thu là thời điểm bắt đầu của mùa thu. Mùa này thường kéo dài từ tháng 9 đến tháng 11 ở Bắc bán cầu và có thể thay đổi tùy theo vị trí địa lý, khí hậu cụ thể.

Mùa thu mang lại nhiều lợi ích cho con người như sự chuyển tiếp giữa các giai đoạn khác nhau trong năm (từ hè sang đông hoặc ngược lại); tạo điều kiện thuận lợi để gieo trồng cây cối phục vụ sản xuất nông nghiệp hay chăn nuôi gia súc... Bên cạnh đó, đây cũng được coi là một dịp lễ quan trọng tại Việt Nam với Tết Trung thu diễn ra vào ngày 15 tháng 8 âm lịch hàng năm.

Nhìn chung, mùa thu không chỉ đơn thuần gắn liền với những hoạt động sinh hoạt đời thường mà còn đem tới cảm giác thư thái khi tiết trời trở nên mát mẻ hơn sau chuỗi nắng nóng oi bức suốt cả mùa hè. 

Tuy nhiên, cần lưu ý rằng nhiệt độ trung bình giảm dần qua mỗi năm khiến việc dự
```
**M1_qlora:**
```text
hàng cây rụng lá vàng rơi xuống
đường phố buồn tênh vắng bóng người
```

### Mẫu 2 (`t02` — Dạng `A`)
```text
### Câu hỏi: Nỗi nhớ quê hương

### Trả lời:
```
**M0_baseline:**
```text
Tôi không thể hình dung ra được nỗi nhớ nhà. Nhưng bạn có muốn biết thêm về nó?
```
**M1_qlora:**
```text
hồn em như chiếc lá rơi rơi
rơi xuống lòng sông nước chảy xuôi
thả hồn theo dòng sông bát ngát
bến vắng chiều đông lặng lẽ trôi
```

### Mẫu 3 (`t03` — Dạng `B`)
```text
### Câu hỏi: Hãy viết một đoạn thơ về cảnh chiều tà bên sông quê, sử dụng ngôn ngữ cô đọng và giàu hình ảnh.

### Trả lời:
```
**M0_baseline:**
```text
Chiều buông xuống dòng sông quê,
Gío đưa mái tóc bồng bềnh theo làn gió thoảng bay qua.
Dọc bờ đê cỏ xanh rì rào,
Mùi hoa dại thoang thoảng hương thơm tràn ngập không gian.
```
**M1_qlora:**
```text
hoàng hôn tím cuối chân trời
bến đò xưa đã vắng người chờ ai
thuyền trôi nổi bồng bềnh mây
mình anh với bóng dài vai tháng ngày
```

### Mẫu 4 (`t04` — Dạng `B`)
```text
### Câu hỏi: Viết một đoạn thơ mang cảm xúc hoài niệm về đêm trăng mùa thu.

### Trả lời:
```
**M0_baseline:**
```text
Khi màn đêm buông xuống, ánh sáng của vầng trăng bắt đầu lan tỏa khắp không gian. Ánh đèn đường vàng vọt như những vì sao lung linh trên bầu trời cao rộng kia. Mùi hương hoa sữa nồng nàn thoang thoảng trong gió se lạnh khiến lòng tôi càng thêm xao xuyến bồi hồi khi nhớ lại kỷ niệm xưa cũ...

Trong khoảnh khắc tĩnh lặng ấy, chỉ có tiếng gió xào xạc qua từng kẽ lá và tiếng côn trùng rả rích hòa quyện vào nhau tạo nên bản giao hưởng du dương bất tận giữa đất trời bao la...
```
**M1_qlora:**
```text
hoài niệm đêm thu vàng rơi lá
trăng tỏa ánh sáng ngập tràn đường
thơ thẩn hồn ta dạo bước lang thang
lặng lẽ ngắm nhìn ánh trăng thu ấy
```

### Mẫu 5 (`t05` — Dạng `C`)
```text
### Câu hỏi: Viết tiếp đoạn thơ về cảnh đêm trăng nơi quê nhà.

Ngữ cảnh:
Trăng treo lặng lẽ bên thềm vắng

### Trả lời:
```
**M0_baseline:**
```text
Lung linh tỏa sáng khắp làng quê
Đêm về tĩnh mịch canh khuya
Vầng trăng vàng nhạt như mơ mộng chờ
```
**M1_qlora:**
```text
hồn em xao xuyến bao chiều thương
```

### Mẫu 6 (`t06` — Dạng `C`)
```text
### Câu hỏi: Viết tiếp đoạn thơ theo chủ đề quê hương.

Ngữ cảnh:
Chiều buông khói tỏa bên triền núi

### Trả lời:
```
**M0_baseline:**
```text
Thấp thoáng quê nhà hiện trước mắt
Mây trắng bay về nơi viễn xứ xa xôi
Một cánh chim trời bay mãi miết
Trên đỉnh non cao như gọi mời
Qúa khứ một thời vang bóng mãi
Quê hương muôn thuở vẫn còn đây
```
**M1_qlora:**
```text
hương chiều vương vấn quyện lưng đồi
triền núi xa mờ in bóng ngả
thấp thoáng mây bay lả tả trôi
```

### Mẫu 7 (`poem_061961` — Dạng `A`)
```text
### Câu hỏi: Mẹ và con

### Trả lời:
```
**Thơ gốc tham chiếu (Reference):**
```text
ngày ngày mẹ tôi đi chợ
vai nặng gầy khi gánh nợ hàng rau
rau tươi giờ đã phai màu
mẹ tôi lam lũ dãi dầu vì con

mong con mau lớn nhanh khôn
để mẹ bớt khổ khi còn nặng vai
sức con tốt chí anh tài
vươn mình gánh vác xứng trai quê nhà
```
**M0_baseline:**
```text
Tôi không thể duyệt Internet hoặc truy cập thông tin. Tuy nhiên, tôi có thể cung cấp cho bạn một số hướng dẫn chung về cách thực hiện cuộc gọi điện thoại giữa mẹ và con.

Trước tiên, hãy đảm bảo rằng cả hai thiết bị được kết nối với cùng mạng Wi-Fi tại nhà của bạn (nếu cần). Nếu chúng ở trên các mạng khác nhau, tốt nhất nên sử dụng VPN để mã hóa liên lạc trong khi truyền qua mạng công cộng như internet.

Tiếp theo, mở ứng dụng nhắn tin / gọi video mà người dùng thường xuyên gửi và nhận từ mẹ mình. 

Trên thiết bị đầu tiên:

* Nhấn vào tên của người đó trong danh bạ.
* Nhập số điện thoại di động của họ bằng bàn phím ảo rồi nhấn Enter. (Bạn sẽ thấy màn hình hiển thị địa chỉ email nếu chưa nhập.)
* Nhập mã xác minh được gửi đến thiết bị kia sau vài giây kể từ thời điểm gửi yêu cầu ban đầu.
* Ch
```
**M1_qlora:**
```text
hãy nhớ thương nhau suốt đời mẹ nhé
```

### Mẫu 8 (`poem_107527` — Dạng `C`)
```text
### Câu hỏi: Viết tiếp đoạn thơ về cảnh đêm trăng nơi quê nhà, gợi lên nỗi nhớ da diết.

Ngữ cảnh:
một lần lỡ tiển đưa nhau
là đành ôm lấy những đau đớn lòng
một khi thuyền đã sang sông
chắc gì nhớ mãi người trông người chờ

### Trả lời:
```
**Thơ gốc tham chiếu (Reference):**
```text
em về trọn vẹn ước mơ
riêng ta lặng lẽ dệt thơ não hồn
ta về ta đắp mộ chôn
một con tim nhỏ bềnh bồng nhựa yêu
ta về gom hết cô liêu
mà đem cất giữa từng chiều gió wa
ta về gom hết ngọc ngà
yêu thương ngày cũ gửi wa sông buồn
```
**M0_baseline:**
```text
Thôi đành ôm mộng bơ vơ
Chờ ai có biết bao giờ cho nguôi
Nửa đời chưa thỏa tình ơi
Sầu vương gối lẻ lệ rơi tuôn dòng
Đêm nay lại vắng cô phòng
Lang thang nhặt cánh hoa rừng đem phơi
```
**M1_qlora:**
```text
hôm nay ngắm ánh trăng mờ
lòng em chợt nghĩ đến giờ chia xa
thuyền ai neo bến sông ta
bao năm rồi vẫn mặn mà thủy chung
```

### Mẫu 9 (`poem_128057` — Dạng `B`)
```text
### Câu hỏi: Viết về nỗi nhớ người cũ trong không gian tĩnh lặng của buổi chiều, với những hình ảnh về hoa hồng, trăng và mưa.

### Trả lời:
```
**Thơ gốc tham chiếu (Reference):**
```text
ngày em đi hồn ta thành kiêu bạc
chốn sân rêu thấm đẫm những môi cười
trăng đã dại ta càng thêm ngây dại
quấn nợ đời ném trả mắt môi tươi

tặng cho em một đoá hồng vĩnh cửu
là tim ta rờn rợn sắc mưa buồn
là ma trơi của trời yêu đã mất
nghĩa trang đen những kỷ niệm hồi chuông

vắng ta rồi em cùng ai đi lễ
phố xá quen người đã lạ xa rồi
bên ai đó nếu em còn thương nhớ
chỉ làm duyên cho khéo cuộc chia phôi

ta cay độc rồi khoác tay dĩ vãng
lạnh lùng mưa lạnh lùng gió em ơi
đường tình ái giờ đây dừng gót ngựa
giữa sa mù của lãnh cảm khôn nguôi
```
**M0_baseline:**
```text
Tôi ngồi đây một mình giữa đêm tối tĩnh mịch. Ánh sáng mờ ảo hắt từ ngoài cửa sổ khiến căn phòng càng thêm u ám hơn bao giờ hết. Nhưng tôi vẫn cảm nhận được hơi thở đều đặn bên tai khi chìm vào giấc ngủ say sưa. 

Trong mơ màng đó vang lên tiếng bước chân nhẹ nhàng tiến lại gần giường nơi tôi đang nằm im lìm như một xác chết biết đi vậy... Tôi nghe thấy giọng nói trầm ấm quen thuộc: "Anh xin lỗi vì đã làm phiền em lúc này!". Một câu nói nhẹ nhàng nhưng lại đầy sự hối hận muộn màng...

Nhưng ngay sau lời xin lỗi ấy là cả bầu trời ký ức ùa đến tràn ngập tâm trí tôi. Những kỷ niệm tươi đẹp nhất hiện ra rõ nét từng chi tiết nhỏ bé nhất: nụ cười rạng rỡ trên khuôn mặt người phụ nữ mà tôi yêu thương suốt quãng đời. Tiếng mưa rơi tí tách bên ô cửa sổ cùng ánh trăng dịu dàng soi sáng khắp mọi nơi dường như
```
**M1_qlora:**
```text
hồn em như hạt mưa rơi
vẫn âm thầm đọng trên môi anh nồng nàn
chiều nay mưa vẫn buồn hơn
mưa rớt dài từng con đường vắng tanh
bỗng đâu có bóng hình xinh
đứng bên hiên ngóng chờ anh lối về
```

### Mẫu 10 (`poem_156698` — Dạng `C`)
```text
### Câu hỏi: Viết tiếp đoạn thơ về cảnh vật hiện tại phản ánh nỗi lòng của người đang nhớ.

Ngữ cảnh:
tình theo gió thoáng bay vào quên lãng
cánh hoa tàn năm tháng vẫn trọi trơ

### Trả lời:
```
**Thơ gốc tham chiếu (Reference):**
```text
ở chốn đây lặng lẽ siết tâm khờ
đêm hiu quạnh mộng mơ rồi trăn trở
anh ngược lối ta không tròn chữ nợ
em âm thầm nhung nhớ suốt năm canh
tiếng yêu thương mòn mỏi cứ tròng trành
sầu mệnh hẩm mong manh hồn rệu rã
thời gian nỡ cuốn trôi đi tất cả
còn rớt đây băng giá phủ quanh đời
mảnh tim gầy thêm nhức nhối tả tơi
đành cam phận rệu rời trong men ái
bao kỷ niệm ngày xưa thề dệt trải
nay lạnh lùng trả lại giữa hư vô
ngọt ngào xa đau đớn mãi dập vồ
vườn loan bỗng cằn khô mờ hương phấn
```
**M0_baseline:**
```text
Thôi đành thôi nhé em ơi
Ngàn năm tình ái cũng vơi như lòng
Nửa đời qua cũng là xong
Hồn tôi đã chết giữa dòng phù sinh
```
**M1_qlora:**
```text
hồn em đã hóa thành mây trắng xóa
theo gió bay đi mất chẳng còn gì
```

### Mẫu 11 (`poem_130783` — Dạng `C`)
```text
### Câu hỏi: Viết tiếp đoạn thơ về người con gái ôm chàng trai năm cũ tại chốn này.

Ngữ cảnh:
trên dốc đá tôi mơ màng đưa mắt
ngắm mây trời bay lất phất xung quanh
bạch vân sơn như tiên cảnh bồng lai
núi yên tử đắm say hồn lữ khách

### Trả lời:
```
**Thơ gốc tham chiếu (Reference):**
```text
cũng từ đó hai đứa mình xa cách
tôi phương này em hỡi ở nơi đâu
một bóng hình năm tháng vẫn khắc sâu
tim đau nhói khi nhớ về kỷ niệm
gọi tên em mà nghe lòng chết lịm
như hôm nào tôi vội bước quay đi
bỏ đằng sau dòng lệ đẫm bờ mi
làn tóc rối bơ phờ trong gió buốt
mong trời phật cho ta tròn nguyện ước
khiến xui mình đi lạc bước qua đây
tại chốn này nơi triền dốc đầy mây
người con gái ôm chàng trai năm cũ
```
**M0_baseline:**
```text
Tôi ngồi đây ngắm bạch vân sơn
như tiên cảnh bồng lai hiện ra
tôi muốn nói với mây ngàn năm ấy
rằng cõi đời còn đẹp lắm em ơi
```
**M1_qlora:**
```text
hồn lang thang lạc lối chốn u minh
dòng suối mát rượi bên sườn núi
thoảng hương thơm ngát cõi thiền tâm
tôi vẫn nhớ bóng hình cô gái nhỏ
```

### Mẫu 12 (`poem_002509` — Dạng `B`)
```text
### Câu hỏi: Mô tả cảnh vật quê hương với những cây gạo, cây nhãn và dòng suối, gợi lên nỗi nhớ về tuổi trẻ đã qua.

### Trả lời:
```
**Thơ gốc tham chiếu (Reference):**
```text
gốc gạo đơm bông rực sắc trời
khơi nguồn kỷ niệm mãi đầy vơi
qua rừng nậm ún còn in nẻo
dòng suối co phương vẫn vẳng lời
ngắm cội ban già tâm trạng níu
trông hàng nhãn trẻ nỗi niềm khơi
bao năm gắn bó lòng luôn nhớ
một thuở đôi mươi thật tuyệt vời
```
**M0_baseline:**
```text
Quê tôi là một vùng đất nông thôn nằm cạnh con sông lớn. Những cánh đồng lúa xanh mướt trải dài đến tận chân trời như những tấm thảm xanh ngọc bích khổng lồ dưới bầu trời trong vắt không gợn mây. 

Những cây gạo cao vút, cành lá sum suê tỏa bóng râm mát rượi cả góc sân đình làng cổ kính rêu phong nép mình bên bờ ruộng. Cây gạo sừng sững đứng đó hàng trăm năm nay chứng kiến bao thăng trầm của lịch sử nơi đây mà vẫn hiên ngang bất khuất trước mưa nắng thời gian.

Ở phía xa kia có tiếng suối chảy róc rách từ thượng nguồn đổ xuống làm cho lòng người nhẹ nhõm thanh thản biết nhường nào sau mỗi ngày làm việc mệt mỏi chốn đô thành tấp nập ngược xuôi mưu sinh cơm áo gạo tiền vất vả mưu sinh.

Cách đó vài bước đi bộ thôi còn xuất hiện thêm hình ảnh của cây nhãn đang vươn mình đón ánh mặt trời rực rỡ chiếu xuống tạo nên khung cảnh
```
**M1_qlora:**
```text
cây gạo đỏ rực như muốn đốt cháy cả không gian, sừng sững đứng bên đường làng. Cây gạo là biểu tượng của làng quê tôi - làng cổ Đông An nơi tôi sinh ra từ thuở bé thơ đến khi trưởng thành vẫn giữ được nét đẹp văn hóa truyền thống dân tộc Việt Nam ta luôn tự hào.

những cây nhãn đứng ngay ngắn trước cổng nhà tôi với chùm quả nặng trĩu đang chờ đợi người hái để thưởng thức cái ngon ngọt của cây trái đất mẹ ban tặng cho con cháu họ hàng nhà nhãn chúng tôi mỗi khi hè về thơm ngát nồng nàn vị ngọt ngào ấy còn mang lại cho người dân làng tôi cuộc sống ấm no hạnh phúc hơn nữa...

dòng suối xanh ngắt chảy róc rách dưới chân cầu tạo nên bản nhạc êm đềm mà sâu lắng ru hồn ta vào cõi mộng mơ thanh bình giữa chốn đồng quê yên ả này khiến lòng ta thêm yêu mến quê hương mình biết bao nhiêu...
```
