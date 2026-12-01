# zlivewall

โปรเจกต์เรนเดอร์ Live Wallpaper แบบวนซ้ำสำหรับ Hidamari ตัวอย่างคือ Bianca v4 วิดีโอ Full HD 60 FPS ความยาว 12.8 วินาที

## ใช้งาน

โปรเจกต์ทดสอบบน Ubuntu ด้วย Python 3.14 และ FFmpeg คำสั่งชุดนี้ใช้ Pycairo จากระบบเมื่อเวอร์ชันตรงกับ `requirements.txt` หากต้องคอมไพล์ Pycairo ผ่าน pip เครื่องต้องมี Cairo development headers และ `pkg-config`

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p output
.venv/bin/python animate.py frame 2.1 output/preview.png
.venv/bin/python animate.py encode output/bianca-live-v4.mp4
```

นำ MP4 จาก `output/` ไปเลือกใน Hidamari ได้เลย เพิ่ม `--preview` ท้ายคำสั่ง `encode` เพื่อเรนเดอร์คลิปทดลองความละเอียด 960×540 ที่ 24 FPS

## แก้แอนิเมชัน

- ภาพต้นฉบับอยู่ใน `assets/bianca_03.png` แนวตัดชิ้นภาพอยู่ใน `rig.svg` และตำแหน่งชิ้น PNG อยู่ใน `layers/positions.json`
- `Animation.frame` ใน `animate.py` กำหนดจังหวะหายใจและการเคลื่อนไหวของปอยผม แขน ศีรษะ และผ้า
- ถ้าแก้แนวตัดใน `rig.svg` ให้รัน `.venv/bin/python animate.py build` เพื่อสร้าง PNG ใน `layers/` ใหม่ หากแก้ PNG โดยตรงให้เรนเดอร์จาก PNG ที่แก้ได้เลย
- `blink-v3.npz` เก็บจังหวะกะพริบตาที่จัดตำแหน่งมาจาก Bianca v3 หากต้องสร้างข้อมูลตาใหม่ ให้รัน `.venv/bin/python build_blink_reference.py /path/to/bianca-live-v3.mp4`

โค้ดกับไฟล์แยกชั้นเก็บอยู่ใน Git ส่วนไฟล์ส่งออกและสภาพแวดล้อม Python อยู่ในเครื่อง ไฟล์ MP4 สามารถแนบกับ GitHub Releases เมื่อเผยแพร่เวอร์ชันได้
