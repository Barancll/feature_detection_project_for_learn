import cv2 as cv
import numpy as np

def run_continuous_tracking():
    # 1. Video Kaynağını Belirle
    # ---------------------------------------------------------
    input_video_path = 'vids/test_videos_30sn.mp4'
    cap = cv.VideoCapture(input_video_path)

    if not cap.isOpened():
        print("Hata: Video dosyası açılamadı!")
        return

    # 2. Kayıt Ayarları (VideoWriter)
    # ---------------------------------------------------------
    # Videonun orijinal boyutlarını ve FPS değerini alıyoruz
    frame_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv.CAP_PROP_FPS))

    # Kayıt edilecek dosya ayarları
    output_path = 'outputs/continuous_tracking_output.mp4'
    fourcc = cv.VideoWriter_fourcc(*'mp4v') # MP4 formatı için codec
    out = cv.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    # 3. Parametreler
    # ---------------------------------------------------------
    # Lucas-Kanade (Optical Flow) Parametreleri
    lk_params = dict(winSize  = (15, 15), # Algoritmanın hareketi aradığı pencere boyutu (Piksel)
                     maxLevel = 2,        # Görüntü piramidi seviyesi (Büyük hareketleri yakalamak için 2 iyidir)
                     criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))

    # Shi-Tomasi Köşe Algılama Parametreleri (Yeni noktalar için)
    feature_params = dict(maxCorners   = 200, # Aynı anda takip edilecek maksimum nokta sayısı
                          qualityLevel = 0.3, # Köşe kalitesi (0.3 altındakileri görmezden gel)
                          minDistance  = 7,   # İki nokta arasındaki minimum mesafe (Birbirine çok yakın olmasınlar)
                          blockSize    = 7)   # Hesaplama için blok boyutu

    # 4. Değişkenler
    # ---------------------------------------------------------
    tracks = []          # Takip edilen noktaların koordinat geçmişini (kuyruğunu) tutan liste
    detect_interval = 5  # Her 5 karede bir yeni nokta araması yapacağız (Performans için sürekli aramıyoruz)
    frame_idx = 0        # Kare sayacı

    # 5. Ana Döngü
    # ---------------------------------------------------------
    while True:
        ret, frame = cap.read()
        if not ret: break # Video bittiyse döngüden çık

        frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) # İşlemciyi yormamak için griye çevir
        vis = frame.copy() # Üzerine çizim yapacağımız kopya görüntü (Orijinali bozmayalım)

        # A) EĞER ELİMİZDE TAKİP EDİLEN NOKTA VARSA -> Optical Flow Hesapla
        if len(tracks) > 0:
            img0, img1 = prev_gray, frame_gray
            
            # Listemizdeki son bilinen noktaları (p0) numpy formatına çeviriyoruz
            p0 = np.float32([tr[-1] for tr in tracks]).reshape(-1, 1, 2)
            
            # İleri Yönlü Akış: Önceki kareden (img0) şimdiki kareye (img1) noktalar nereye gitti?
            # p1: Yeni koordinatlar, st: Bulundu mu? (1/0), err: Hata oranı
            p1, st, err = cv.calcOpticalFlowPyrLK(img0, img1, p0, None, **lk_params)
            
            # Geri Yönlü Akış (Back-tracking Check): Sağlama yapıyoruz.
            # Şimdiki kareden geriye doğru hesaplayınca başladığımız yere dönüyor muyuz?
            p0r, st_back, err_back = cv.calcOpticalFlowPyrLK(img1, img0, p1, None, **lk_params)
            
            # İleri-Geri farkını hesapla. Eğer fark çoksa takip hatalıdır.
            d = abs(p0 - p0r).reshape(-1, 2).max(-1)
            good = d < 1 # Sadece hatası 1 pikselden az olanları "iyi nokta" kabul et
            
            new_tracks = [] # Güncellenmiş, temizlenmiş listemiz
            
            # Tüm noktaları tek tek kontrol et ve çiz
            for tr, (x, y), good_flag in zip(tracks, p1.reshape(-1, 2), good):
                if not good_flag:
                    continue
                tr.append((x, y))
                if len(tr) > 10:  # Son 10 pozisyonu tut
                    del tr[0]
                new_tracks.append(tr)
                cv.circle(vis, (int(x), int(y)), 2, (0, 255, 0), -1)
            
            tracks = new_tracks
            cv.polylines(vis, [np.int32(tr) for tr in tracks], False, (0, 255, 0))


        # B) TAKVİYE MEKANİZMASI (Replenishment)
        # Belirli aralıklarla (detect_interval) veya hiç nokta kalmadıysa yeni nokta ara
        if frame_idx % detect_interval == 0:
            mask = np.zeros_like(frame_gray)
            mask[:] = 255
            for x, y in [np.int32(tr[-1]) for tr in tracks]:
                cv.circle(mask, (int(x), int(y)), 5, 0, -1)
            p = cv.goodFeaturesToTrack(frame_gray, mask=mask, **feature_params)
            if p is not None:
                for x, y in np.float32(p).reshape(-1, 2):
                    tracks.append([(x, y)])

        # Döngü sonu işlemleri
        frame_idx += 1
        prev_gray = frame_gray # Şimdiki kareyi, bir sonraki tur için "önceki" yap
        
        # Sonucu kaydet ve göster
        out.write(vis)
        cv.imshow('Surekli Optik Akis Takibi', vis)

        # ESC tuşu ile çıkış (27 ASCII kodu)
        if cv.waitKey(10) & 0xFF == 27:
            break

    # 6. Temizlik
    # ---------------------------------------------------------
    cap.release()
    out.release()  # ÖNEMLİ: VideoWriter'ı kapat
    cv.destroyAllWindows()
    print(f"İşlem tamamlandı. Video kaydedildi: {output_path}")

if __name__ == "__main__":
    run_continuous_tracking()