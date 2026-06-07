# Task 3: Multimodal Housing Price Prediction

**Objective:** Predict housing prices using both 
structured data and house images.

**Dataset:** 
- Tabular: California Housing Dataset (500 samples)
- Images: Synthetic house images (generated via PIL)

**Models:**
- Tabular Only: Linear Regression
- Multimodal: Tabular + CNN features (Linear Regression)

**CNN:** Pre-trained ResNet18 for image feature extraction

**Key Results:**
- Combined tabular + image features
- CNN features reduced to 50 dims using PCA
- Evaluated using MAE and RMSE

**Tools:** Python, PyTorch, ResNet18, Scikit-learn,
PIL, Pandas, Google Colab T4 GPU
