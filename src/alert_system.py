predicted_ghi = 282.35

threshold = 400

if predicted_ghi < threshold:
    print("ALERT: Ramp Down Expected in 15 Minutes")
else:
    print("Normal Solar Generation Expected")