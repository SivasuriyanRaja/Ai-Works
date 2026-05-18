# ==========================================================
# 💳 CREDIT CARD FRAUD DETECTION — FINAL FULL VERSION
# ==========================================================

# ----------------------------------------------------------
# 0️⃣ Install & Load All Required Packages
# ----------------------------------------------------------
packages <- c("caret", "randomForest", "ggplot2", "dplyr")
for (p in packages) {
  if (!require(p, character.only = TRUE)) {
    install.packages(p, dependencies = TRUE)
    library(p, character.only = TRUE)
  }
}

# ----------------------------------------------------------
# 1️⃣ Load Dataset
# ----------------------------------------------------------
file_path <- "C:/Users/sivas/Desktop/rpro/data/finaldataset.csv"  # 🔹 Change path if needed
data <- read.csv(file_path)
cat("✅ Dataset loaded successfully!\n")
cat("Rows:", nrow(data), " | Columns:", ncol(data), "\n\n")

# ----------------------------------------------------------
# 2️⃣ Detect Target Column (Fraud / Class)
# ----------------------------------------------------------
target_col <- NULL
for (c in c("Class", "class", "Fraud", "fraud", "Target", "target", "IsFraud")) {
  if (c %in% names(data)) {
    target_col <- c
    break
  }
}

if (is.null(target_col)) {
  target_col <- names(data)[ncol(data)]
  cat("⚠️ Target column not found, using last column:", target_col, "\n\n")
} else {
  cat("✅ Target column detected:", target_col, "\n\n")
}

# Convert target to factor
data[[target_col]] <- as.factor(data[[target_col]])

# ----------------------------------------------------------
# 3️⃣ Remove ID-like and High-Cardinality Columns
# ----------------------------------------------------------
id_like <- grep("id|ID|Id|TransactionID|transactionid|MerchantID", names(data), value = TRUE)
if (length(id_like) > 0) {
  data <- data[, !(names(data) %in% id_like)]
  cat("🗑️ Removed ID-like columns:", paste(id_like, collapse = ", "), "\n")
}

# Remove string columns with too many unique values
cat_cols <- names(data)[sapply(data, is.character)]
for (col in cat_cols) {
  if (length(unique(data[[col]])) > 50) {
    data[[col]] <- NULL
    cat("🗑️ Removed high-cardinality column:", col, "\n")
  }
}

# ----------------------------------------------------------
# 4️⃣ Check Numeric Columns
# ----------------------------------------------------------
num_cols <- names(data)[sapply(data, is.numeric)]
if (length(num_cols) == 0) {
  stop("❌ No numeric columns found. Please add a numeric column like 'Amount'.")
}

# ----------------------------------------------------------
# 5️⃣ Train/Test Split
# ----------------------------------------------------------
set.seed(123)
train_idx <- caret::createDataPartition(data[[target_col]], p = 0.8, list = FALSE)
train <- data[train_idx, ]
test  <- data[-train_idx, ]
cat("✅ Dataset split: 80% train, 20% test\n\n")

# ----------------------------------------------------------
# 6️⃣ Train Random Forest Model
# ----------------------------------------------------------
cat("🚀 Training Random Forest model...\n")
formula_str <- paste(target_col, "~ .")
model <- randomForest::randomForest(as.formula(formula_str), data = train, importance = TRUE)
cat("✅ Model training completed!\n\n")

# ----------------------------------------------------------
# 7️⃣ Evaluate Model
# ----------------------------------------------------------
pred <- predict(model, test)
cat("📊 Confusion Matrix:\n")
print(caret::confusionMatrix(pred, test[[target_col]]))

# ----------------------------------------------------------
# 8️⃣ Visualization — Fraud vs Non-Fraud by Amount
# ----------------------------------------------------------
amount_col <- NULL
for (c in c("Amount", "amount", "TransactionAmt", "amt")) {
  if (c %in% names(data)) {
    amount_col <- c
    break
  }
}

if (!is.null(amount_col)) {
  cat("\n📈 Plotting Fraud vs Non-Fraud transaction distribution...\n")
  plot1 <- ggplot2::ggplot(data, ggplot2::aes_string(x = amount_col, fill = target_col)) +
    ggplot2::geom_histogram(bins = 20, alpha = 0.6, position = "identity") +
    ggplot2::theme_minimal() +
    ggplot2::labs(title = "Fraud vs Non-Fraud Transaction Distribution",
                  x = "Transaction Amount", y = "Count")
  print(plot1)
  # Save the plot
  ggsave("fraud_distribution.png", plot = plot1, width = 7, height = 5)
  cat("💾 Plot saved as fraud_distribution.png\n")
} else {
  cat("⚠️ No numeric 'Amount' column found for visualization.\n")
}

# ----------------------------------------------------------
# 9️⃣ Manual User Input for Fraud Prediction
# ----------------------------------------------------------
cat("\n💡 Enter transaction details to check if it's fraud:\n")

num_cols <- names(data)[sapply(data, is.numeric)]
num_cols <- setdiff(num_cols, target_col)
user_input <- as.data.frame(matrix(NA, nrow = 1, ncol = length(num_cols)))
colnames(user_input) <- num_cols

for (col in num_cols) {
  val <- suppressWarnings(as.numeric(readline(prompt = paste0("Enter ", col, ": "))))
  if (is.na(val)) {
    user_input[[col]] <- mean(train[[col]], na.rm = TRUE)
    cat("⚠️ Invalid or blank input — using average value for", col, "\n")
  } else {
    user_input[[col]] <- val
  }
}

# ----------------------------------------------------------
# 🔟 Predict Fraud for User Input
# ----------------------------------------------------------
user_pred <- predict(model, user_input)
cat("\n======================================\n")
cat("🔍 FRAUD DETECTION RESULT\n")
cat("👉 Predicted Class:", as.character(user_pred), "\n")
cat("======================================\n\n")

# ----------------------------------------------------------
# 1️⃣1️⃣ Show User Transaction on Histogram
# ----------------------------------------------------------
if (!is.null(amount_col)) {
  user_amount <- user_input[[amount_col]]
  plot2 <- ggplot2::ggplot(data, ggplot2::aes_string(x = amount_col, fill = target_col)) +
    ggplot2::geom_histogram(bins = 20, alpha = 0.6, position = "identity") +
    ggplot2::geom_vline(xintercept = user_amount, color = "blue", size = 1.2, linetype = "dashed") +
    ggplot2::annotate("text", x = user_amount, y = 1, label = paste("Your Input =", round(user_amount, 2)),
                      color = "blue", vjust = -0.5, size = 4) +
    ggplot2::theme_minimal() +
    ggplot2::labs(title = "Fraud vs Non-Fraud with Your Transaction",
                  x = "Transaction Amount", y = "Count")
  print(plot2)
  ggsave("user_transaction_plot.png", plot = plot2, width = 7, height = 5)
  cat("💾 User transaction plot saved as user_transaction_plot.png\n")
} else {
  cat("⚠️ No numeric 'Amount' column for user transaction graph.\n")
}

cat("\n✅ All tasks complete successfully!\n")


