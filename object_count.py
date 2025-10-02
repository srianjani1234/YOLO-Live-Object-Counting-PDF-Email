from ultralytics import YOLO
import cv2
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import smtplib
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email import encoders
import time

# ----------------------------
# Email configuration
# ----------------------------
sender_email = "vanjani081@gmail.com"
receiver_email = "vennasrividya1@gmail.com"
password = "zduz ebhc tgyv wanj"  # use App Password if Gmail

# ----------------------------
# Load YOLO model
# ----------------------------
model = YOLO("yolov8n.pt")

# ----------------------------
# Open webcam
# ----------------------------
cap = cv2.VideoCapture(0)

# ----------------------------
# Counts only for selected objects
# ----------------------------
object_counts = {"person": 0, "bottle": 0, "cell phone": 0}
allowed_classes = set(object_counts.keys())
currently_visible = set()

# ----------------------------
# Run detection loop
# ----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    detected_now = set()

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]

            if cls_name in allowed_classes:
                detected_now.add(cls_name)

                if cls_name not in currently_visible:
                    object_counts[cls_name] += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, f"{cls_name}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    currently_visible = detected_now

    y_offset = 30
    for obj, count in object_counts.items():
        cv2.putText(frame, f"{obj}: {count}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        y_offset += 30

    cv2.imshow("YOLO Webcam - Object Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# ----------------------------
# Wait for 23 hours
# ----------------------------
print("Waiting for 23 hours before generating PDF...")
time.sleep(24 * 3600)  # 23 hours in seconds

# ----------------------------
# Generate PDF
# ----------------------------
pdf_file = "object_counts.pdf"
c = canvas.Canvas(pdf_file, pagesize=letter)
c.setFont("Helvetica", 14)
c.drawString(100, 750, "Object Detection Counts Report")

y_pos = 700
for obj, count in object_counts.items():
    c.drawString(100, y_pos, f"{obj}: {count}")
    y_pos -= 30

c.save()
print(f"PDF generated: {pdf_file}")

# ----------------------------
# Send PDF via email
# ----------------------------
msg = MIMEMultipart()
msg["From"] = sender_email
msg["To"] = receiver_email
msg["Subject"] = "Object Detection Counts Report"

body = "Attached is the object detection counts report PDF."
msg.attach(MIMEText(body, "plain"))

with open(pdf_file, "rb") as attachment:
    part = MIMEBase("application", "octet-stream")
    part.set_payload(attachment.read())
    encoders.encode_base64(part)
    part.add_header(
        "Content-Disposition",
        f"attachment; filename= {pdf_file}",
    )
    msg.attach(part)

try:
    server = smtplib.SMTP("smtp.gmail.com", 587)
    server.starttls()
    server.login(sender_email, password)
    server.sendmail(sender_email, receiver_email, msg.as_string())
    server.quit()
    print("Email sent successfully!")
except Exception as e:
    print(f"Error sending email: {e}")
