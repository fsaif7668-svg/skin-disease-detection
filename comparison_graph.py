import matplotlib.pyplot as plt

# 1.   البيانات
studies = ["Allugunti (2020)", "Agarwal (2021)", "Kausar (2021)", "Proposed System"]
accuracies = [88.83, 73.0, 91.8, 96.0]

# 2. تحديد الألوان (رمادي للأبحاث التانية وأزرق لمشروعي )
colors = ['#bdc3c7', '#bdc3c7', '#bdc3c7', '#2563eb'] 

# 3. إنشاء الرسم البياني
plt.figure(figsize=(10, 6))
bars = plt.bar(studies, accuracies, color=colors, width=0.6)

# 4. إضافة نسبة الدقة فوق كل عمود 
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval}%', 
             ha='center', va='bottom', fontsize=12, fontweight='bold')

# 5. تنسيق المحاور والعناوين
plt.ylim(0, 115) # مساحة إضافية فوق الأعمدة للأرقام
plt.ylabel('Accuracy Percentage (%)', fontsize=12, fontweight='bold')
plt.title('Comparative Study: System Accuracy vs. Related Works', fontsize=14, fontweight='bold', pad=20)
plt.grid(axis='y', linestyle='--', alpha=0.3)

# 6. حفظ الصورة
plt.tight_layout()
plt.savefig("comparison_chart.png", dpi=300)
plt.show()