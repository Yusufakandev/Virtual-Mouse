import cv2
import mediapipe as mp
import pyautogui
import time

# Webcam açılıyor
cap = cv2.VideoCapture(0)

# Çözünürlük ayarları: Daha geniş bir alan için çözünürlük artırıldı
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1600)  # Genişlik artırıldı
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 900)  # Yükseklik artırıldı

# Mediapipe el tespiti başlatılıyor
mp_hands = mp.solutions.hands
hand_detector = mp_hands.Hands()
drawing_utils = mp.solutions.drawing_utils

# Ekran boyutları
screen_width, screen_height = pyautogui.size()

# Eşik değeri
CLICK_THRESHOLD = 0.03  # Baş parmak ve işaret parmağı arasındaki mesafe eşik değeri (tıklama için)

while True:
    _, frame = cap.read()
    frame = cv2.flip(frame, 1)  # Görüntüyü yatayda ters çevir
    frame_height, frame_width, _ = frame.shape
    
    # Renk formatını RGB'ye çevir
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  
    
    # El tespiti yapılır
    hand_results = hand_detector.process(rgb_frame)
    
    if hand_results.multi_hand_landmarks:
        for landmarks in hand_results.multi_hand_landmarks:
            # Parmak uçlarının koordinatlarını alıyoruz
            thumb_tip = landmarks.landmark[4]  # Baş parmak ucu
            index_tip = landmarks.landmark[8]  # İşaret parmağı ucu
            pinky_tip = landmarks.landmark[20]  # Serçe parmak ucu
            
            # Ekran koordinatlarına dönüştürme
            x = int(index_tip.x * screen_width)
            y = int(index_tip.y * screen_height)
            
            # Fareyi bu koordinatlara taşıyoruz
            pyautogui.moveTo(x, y)

            # Baş parmak ve işaret parmağı arasındaki mesafeyi hesaplıyoruz
            thumb_index_distance = ((thumb_tip.x - index_tip.x) ** 2 + (thumb_tip.y - index_tip.y) ** 2) ** 0.5
            
            # Baş parmak ve işaret parmağı arasındaki mesafe eşik değerini geçerse, tıklama işlevi çalışır
            if thumb_index_distance < CLICK_THRESHOLD:
                pyautogui.click()  # Sol tıklama
                time.sleep(0.1)  # Tıklama arası bekleme

            # Elin çizilmesi (isteğe bağlı)
            drawing_utils.draw_landmarks(frame, landmarks, mp_hands.HAND_CONNECTIONS)

    # Webcam görüntüsünü ekranda gösteriyoruz
    cv2.imshow("Sanal Fare ve Tıklama", frame)
    
    # 'q' tuşuna basınca çıkılır
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
