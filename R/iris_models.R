suppressPackageStartupMessages({
  library(caret)
  library(randomForest)
  library(e1071)
  library(nnet)
})

# Get command line argument for model type
args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0) {
  stop("Please specify model type: logistic, rf, svm, or knn")
}
model_type <- args[1]

# Set seed for reproducibility
set.seed(123)

# Load and prepare data
data(iris)
cat("Dataset loaded: iris with", nrow(iris), "observations\n")

# Create train/test split
train_idx <- createDataPartition(iris$Species, p = 0.7, list = FALSE)
train_data <- iris[train_idx, ]
test_data <- iris[-train_idx, ]

cat("Training set:", nrow(train_data), "samples\n")
cat("Test set:", nrow(test_data), "samples\n\n")

# Train model based on type
cat("Training", model_type, "model...\n")
start_time <- Sys.time()

if (model_type == "logistic") {
  model <- multinom(Species ~ ., data = train_data, trace = FALSE)
  model_name <- "Multinomial Logistic Regression"
  
} else if (model_type == "rf") {
  model <- randomForest(Species ~ ., data = train_data, 
                        ntree = 500, importance = TRUE)
  model_name <- "Random Forest"
  
} else if (model_type == "svm") {
  model <- svm(Species ~ ., data = train_data, 
               kernel = "radial", cost = 1)
  model_name <- "Support Vector Machine"
  
} else if (model_type == "knn") {
  model <- train(Species ~ ., data = train_data, 
                 method = "knn", 
                 tuneGrid = data.frame(k = c(3, 5, 7)))
  model_name <- "K-Nearest Neighbors"
  
} else {
  stop("Unknown model type. Use: logistic, rf, svm, or knn")
}

end_time <- Sys.time()
training_time <- as.numeric(difftime(end_time, start_time, units = "secs"))

cat("Training completed in", round(training_time, 2), "seconds\n\n")

# Make predictions
predictions <- predict(model, newdata = test_data)

# Calculate accuracy
confusion <- confusionMatrix(predictions, test_data$Species)
accuracy <- confusion$overall['Accuracy']

# Print results
cat("=" , rep("=", 50), "\n", sep = "")
cat("Model:", model_name, "\n")
cat("Accuracy:", round(accuracy * 100, 2), "%\n")
cat("=" , rep("=", 50), "\n\n", sep = "")

print(confusion$table)
cat("\n")
print(confusion$byClass)

# Save results
results <- list(
  model_type = model_type,
  model_name = model_name,
  accuracy = accuracy,
  training_time = training_time,
  confusion_matrix = confusion$table,
  detailed_metrics = confusion$byClass
)

output_file <- paste0("results_", model_type, ".rds")
saveRDS(results, output_file)
cat("\nResults saved to:", output_file, "\n")

# Save model
model_file <- paste0("model_", model_type, ".rds")
saveRDS(model, model_file)
cat("Model saved to:", model_file, "\n")