# Combine and compare results from all models

# Load results from all models
model_types <- c("logistic", "rf", "svm", "knn")
all_results <- list()

cat("Loading results from all models...\n\n")

for (model in model_types) {
  file <- paste0("results_", model, ".rds")
  if (file.exists(file)) {
    all_results[[model]] <- readRDS(file)
    cat("✓ Loaded:", model, "\n")
  } else {
    cat("✗ Missing:", model, "\n")
  }
}

cat("\n")
cat("=" , rep("=", 70), "\n", sep = "")
cat("IRIS DATASET - MODEL COMPARISON SUMMARY\n")
cat("=" , rep("=", 70), "\n\n", sep = "")

# Create summary table
summary_df <- data.frame(
  Model = character(),
  Accuracy = numeric(),
  Training_Time = numeric(),
  stringsAsFactors = FALSE
)

for (model in names(all_results)) {
  res <- all_results[[model]]
  summary_df <- rbind(summary_df, data.frame(
    Model = res$model_name,
    Accuracy = round(res$accuracy * 100, 2),
    Training_Time = round(res$training_time, 3)
  ))
}

# Sort by accuracy
summary_df <- summary_df[order(-summary_df$Accuracy), ]
rownames(summary_df) <- NULL

# Print summary
print(summary_df)

cat("\n")
cat("Best model:", summary_df$Model[1], 
    "with", summary_df$Accuracy[1], "% accuracy\n")
cat("Fastest model:", summary_df$Model[which.min(summary_df$Training_Time)], 
    "trained in", min(summary_df$Training_Time), "seconds\n")

# Save combined summary
saveRDS(list(
  summary = summary_df,
  detailed_results = all_results
), "combined_results.rds")

cat("\nCombined results saved to: combined_results.rds\n")

# Create visualization if ggplot2 is available
if (requireNamespace("ggplot2", quietly = TRUE)) {
  library(ggplot2)
  
  p <- ggplot(summary_df, aes(x = reorder(Model, Accuracy), y = Accuracy)) +
    geom_bar(stat = "identity", fill = "steelblue") +
    geom_text(aes(label = paste0(Accuracy, "%")), 
              hjust = -0.1, size = 4) +
    coord_flip() +
    ylim(0, 105) +
    labs(title = "Model Accuracy Comparison on Iris Dataset",
         x = "Model", y = "Accuracy (%)") +
    theme_minimal() +
    theme(plot.title = element_text(hjust = 0.5, face = "bold"))
  
  ggsave("model_comparison.png", p, width = 8, height = 5, dpi = 300)
  cat("Plot saved to: model_comparison.png\n")
}