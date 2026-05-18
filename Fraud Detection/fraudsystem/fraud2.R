# app.R
library(shiny)
library(caret)
library(randomForest)
library(ggplot2)
library(dplyr)
library(readxl)
library(DT)
library(reshape2)
library(pROC)

options(shiny.maxRequestSize = 50*1024^2)  # allow larger uploads

ui <- fluidPage(
  titlePanel("💳 Fraud Detection Dashboard — Models: Logistic & Random Forest"),
  sidebarLayout(
    sidebarPanel(
      fileInput("file", "Upload CSV/XLSX Dataset", accept = c(".csv", ".xlsx")),
      hr(),
      # allow override of detected target (default last column)
      uiOutput("target_select_ui"),
      sliderInput("split", "Train set proportion (%)", min = 50, max = 90, value = 80),
      numericInput("seed", "Random seed", value = 123, min = 1),
      selectInput("model_choice", "Model to train", choices = c("Logistic Regression", "Random Forest", "Both"), selected = "Both"),
      actionButton("train", "Train Model(s)"),
      hr(),
      h4("Manual Input / Predict"),
      uiOutput("manual_input_ui"),
      actionButton("predict_btn", "Predict from Manual Input"),
      width = 3
    ),
    mainPanel(
      verbatimTextOutput("dataset_info"),
      DTOutput("full_data"),
      hr(),
      verbatimTextOutput("train_info"),
      hr(),
      h3("📈 Visualizations"),
      tabsetPanel(
        tabPanel("Amount Histogram", plotOutput("plot_amount")),
        tabPanel("Class Count", plotOutput("plot_class_count")),
        tabPanel("Correlation Heatmap", plotOutput("plot_corr"))
      ),
      hr(),
      h3("🔢 Model Metrics & Graphs"),
      uiOutput("metrics_ui"),   # dynamic metrics and confusion matrix
      plotOutput("roc_plot"),
      plotOutput("rf_importance"),
      verbatimTextOutput("prediction_result")
    )
  )
)

server <- function(input, output, session) {
  raw_data <- reactiveVal(NULL)
  processed <- reactiveVal(NULL)   # list(train, test, target, numeric_cols, cat_cols)
  models <- reactiveVal(list())    # store trained models
  
  # Read file
  observeEvent(input$file, {
    req(input$file)
    path <- input$file$datapath
    ext <- tools::file_ext(input$file$name)
    if (tolower(ext) %in% c("csv")) {
      df <- read.csv(path, stringsAsFactors = FALSE)
    } else if (tolower(ext) %in% c("xlsx","xls")) {
      df <- read_excel(path)
      df <- as.data.frame(df)
    } else {
      showNotification("Unsupported file type", type = "error")
      return(NULL)
    }
    raw_data(df)
    
    output$full_data <- renderDT({
      datatable(df, options = list(scrollX = TRUE, pageLength = 10), selection = "single")
    })
    
    output$dataset_info <- renderPrint({
      cat("✅ Dataset loaded:", input$file$name, "\n")
      cat("Rows:", nrow(df), "| Columns:", ncol(df), "\n")
      cat("Preview target (last column) name:", names(df)[ncol(df)], "\n")
    })
    
    # dynamic target selector (default last column)
    output$target_select_ui <- renderUI({
      selectInput("target_col", "Select target column (fraud/class):", choices = names(df), selected = names(df)[ncol(df)])
    })
  })
  
  # Preprocess + prepare train/test on Train button
  observeEvent(input$train, {
    req(raw_data(), input$target_col)
    set.seed(input$seed)
    df <- raw_data()
    target_col <- input$target_col
    
    # Ensure target is factor
    df[[target_col]] <- as.factor(df[[target_col]])
    
    # Drop columns with all NA
    df <- df[, colSums(is.na(df)) < nrow(df), drop = FALSE]
    
    # Basic cleaning: convert character columns with <=50 unique to factor, else drop
    char_cols <- names(df)[sapply(df, is.character)]
    for (c in char_cols) {
      if (length(unique(df[[c]])) <= 50) {
        df[[c]] <- as.factor(df[[c]])
      } else {
        df[[c]] <- NULL
      }
    }
    
    # Remove non-informative columns often present
    drop_cols <- intersect(names(df), c("TransactionID","transaction_id","id","ID","tx_id"))
    if (length(drop_cols)) df <- df[, !(names(df) %in% drop_cols), drop = FALSE]
    
    # Keep numeric cols as is; simple imputation: replace NA with median
    num_cols <- names(df)[sapply(df, is.numeric)]
    for (nc in num_cols) df[[nc]][is.na(df[[nc]])] <- median(df[[nc]], na.rm = TRUE)
    
    # Remove columns with near-zero variance
    if (ncol(df) > 1) {
      nzv <- nearZeroVar(df, saveMetrics = TRUE)
      if (any(nzv$nzv)) {
        df <- df[, !nzv$nzv, drop = FALSE]
      }
    }
    
    # Ensure target still in columns
    if (!(target_col %in% names(df))) {
      showNotification("Target column removed during cleaning. Choose another target or upload dataset without high-cardinality text columns.", type = "error")
      return(NULL)
    }
    
    # Partition
    train_idx <- createDataPartition(df[[target_col]], p = input$split/100, list = FALSE)
    train <- df[train_idx, , drop = FALSE]
    test  <- df[-train_idx, , drop = FALSE]
    
    processed(list(train = train, test = test, target = target_col, numeric = num_cols, df_full = df))
    
    output$train_info <- renderPrint({
      cat("✅ Preprocessing complete.\n")
      cat("Training rows:", nrow(train), " | Test rows:", nrow(test), "\n")
      cat("Target:", target_col, "\n")
      cat("Numeric features:", paste(num_cols, collapse = ", "), "\n")
      cat("Selected model:", input$model_choice, "\n")
      cat("\nTraining in progress... check metrics below when ready.")
    })
    
    # Train chosen models (Logistic / RF / Both)
    mod_list <- list()
    features <- setdiff(names(train), target_col)
    if (length(features) == 0) {
      showNotification("No predictor columns available after cleaning.", type = "error")
      return(NULL)
    }
    
    # caret train control
    trctrl <- trainControl(method = "cv", number = 5, classProbs = TRUE, summaryFunction = twoClassSummary, savePredictions = "final")
    # if target has >2 levels, remove twoClassSummary to prevent errors
    binary_target <- length(levels(train[[target_col]])) == 2
    if (!binary_target) {
      trctrl <- trainControl(method = "cv", number = 5, classProbs = TRUE, savePredictions = "final")
    }
    
    # Ensure target levels names are fine for caret twoClassSummary: relevel to have "Positive" and "Negative"? caret expects first level as event?
    # We'll not coerce names here; for ROC/AUC we'll handle dynamically.
    
    # Logistic Regression
    if (input$model_choice %in% c("Logistic Regression", "Both")) {
      # glmnet could be used; we use generalized linear model via caret
      suppressWarnings({
        set.seed(input$seed)
        glm_model <- tryCatch({
          train(
            x = train[, features, drop = FALSE],
            y = train[[target_col]],
            method = "glm",
            family = "binomial",
            trControl = trctrl
          )
        }, error = function(e) {
          # fallback to basic glm via stats if caret fails for multiclass
          glmfit <- glm(as.formula(paste(target_col, "~", paste(features, collapse = " + "))), data = train, family = binomial)
          structure(list(glm = glmfit), class = "basic_glm")
        })
      })
      mod_list$logistic <- glm_model
    }
    
    # Random Forest
    if (input$model_choice %in% c("Random Forest", "Both")) {
      set.seed(input$seed)
      rf_model <- train(
        x = train[, features, drop = FALSE],
        y = train[[target_col]],
        method = "rf",
        importance = TRUE,
        trControl = trctrl
      )
      mod_list$rf <- rf_model
    }
    
    models(mod_list)
    showNotification("✅ Model training finished.", type = "message")
  }) # end observeEvent train
  
  
  # Render visualizations (Amount histogram, Class count, Correlation heatmap)
  output$plot_amount <- renderPlot({
    req(raw_data())
    df <- raw_data()
    amount_col <- intersect(c("Amount","amount","TransactionAmt","amt","amt_usd"), names(df))
    if (length(amount_col) == 0) {
      # pick first numeric column
      num_c <- names(df)[sapply(df, is.numeric)]
      if (length(num_c) == 0) return(NULL)
      amount_col <- num_c[1]
    } else amount_col <- amount_col[1]
    
    p <- ggplot(df, aes_string(x = amount_col)) +
      geom_histogram(bins = 30, alpha = 0.85) +
      theme_minimal() +
      labs(title = "Transaction Amount Distribution", x = amount_col, y = "Count")
    print(p)
  })
  
  output$plot_class_count <- renderPlot({
    req(raw_data(), input$target_col)
    df <- raw_data()
    if (!(input$target_col %in% names(df))) return(NULL)
    ggplot(df, aes_string(x = input$target_col, fill = input$target_col)) +
      geom_bar() +
      theme_minimal() +
      labs(title = "Class Count", x = "Class", y = "Count")
  })
  
  output$plot_corr <- renderPlot({
    req(raw_data())
    df <- raw_data()
    num_df <- df[, sapply(df, is.numeric), drop = FALSE]
    if (ncol(num_df) < 2) return(NULL)
    corr <- cor(num_df, use = "complete.obs")
    melted <- melt(corr)
    ggplot(melted, aes(Var1, Var2, fill = value)) +
      geom_tile() +
      scale_fill_gradient2(low = "red", mid = "white", high = "blue") +
      theme_minimal() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
      labs(title = "Correlation Heatmap", x = "", y = "")
  })
  
  # Dynamic manual input UI based on numeric features after processing
  observe({
    proc <- processed()
    if (is.null(proc)) {
      output$manual_input_ui <- renderUI({
        tagList(
          p("Upload data and train model to get manual input fields.")
        )
      })
      return(NULL)
    }
    num_cols <- proc$numeric
    # ensure numeric columns are present in processed train
    num_cols <- intersect(num_cols, names(proc$train))
    if (length(num_cols) == 0) {
      output$manual_input_ui <- renderUI({
        p("No numeric predictors available for manual input.")
      })
      return(NULL)
    }
    
    output$manual_input_ui <- renderUI({
      tagList(
        lapply(num_cols, function(col) {
          numericInput(
            inputId = paste0("num_", col),
            label = col,
            value = round(median(proc$train[[col]], na.rm = TRUE), 2)
          )
        })
      )
    })
  })
  
  # Predict from manual input
  observeEvent(input$predict_btn, {
    req(models(), processed())
    proc <- processed()
    mods <- models()
    features <- setdiff(names(proc$train), proc$target)
    num_features <- intersect(proc$numeric, features)
    if (length(num_features) == 0) {
      output$prediction_result <- renderPrint({"No numeric features available to predict."})
      return(NULL)
    }
    input_vec <- sapply(num_features, function(col) {
      val <- input[[paste0("num_", col)]]
      if (is.null(val) || is.na(val)) val <- median(proc$train[[col]], na.rm = TRUE)
      val
    })
    input_df <- as.data.frame(t(input_vec), stringsAsFactors = FALSE)
    colnames(input_df) <- num_features
    
    res_text <- ""
    # logistic
    if (!is.null(mods$logistic)) {
      glm_obj <- mods$logistic
      if (inherits(glm_obj, "basic_glm")) {
        pred_prob <- predict(glm_obj$glm, newdata = input_df, type = "response")
        # map to factor levels using 0.5 threshold
        levels_target <- levels(proc$train[[proc$target]])
        # for binary ----- assume second level is "event"
        pred_label <- ifelse(pred_prob >= 0.5, levels_target[2], levels_target[1])
        res_text <- paste0(res_text, "Logistic Prediction: ", pred_label, " (prob=", round(pred_prob,3), ")\n")
      } else {
        prob <- predict(glm_obj, newdata = input_df, type = "prob")
        # take highest prob class
        pred_label <- names(prob)[which.max(prob)]
        pred_prob <- max(prob)
        res_text <- paste0(res_text, "Logistic Prediction: ", pred_label, " (prob=", round(pred_prob,3), ")\n")
      }
    }
    # rf
    if (!is.null(mods$rf)) {
      rf_obj <- mods$rf
      prob <- predict(rf_obj, newdata = input_df, type = "prob")
      pred_label <- names(prob)[which.max(prob)]
      pred_prob <- max(prob)
      res_text <- paste0(res_text, "Random Forest Prediction: ", pred_label, " (prob=", round(pred_prob,3), ")\n")
    }
    output$prediction_result <- renderPrint({
      cat("🔍 Manual Input Prediction\n")
      cat(res_text)
    })
  })
  
  # Metrics UI: Confusion matrix, numeric metrics, ROC and RF importance
  output$metrics_ui <- renderUI({
    req(models(), processed())
    mods <- models()
    proc <- processed()
    tagList(
      if (!is.null(mods$logistic)) verbatimTextOutput("logistic_metrics"),
      if (!is.null(mods$rf)) verbatimTextOutput("rf_metrics"),
      h4("Confusion Matrix (Test Set)"),
      DTOutput("conf_matrix_table")
    )
  })
  
  # compute metrics & confusion matrices
  observe({
    req(models(), processed())
    mods <- models()
    proc <- processed()
    test <- proc$test
    target <- proc$target
    features <- setdiff(names(test), target)
    
    # prepare storage
    cm_bind <- NULL
    
    # Logistic predictions
    if (!is.null(mods$logistic)) {
      glm_obj <- mods$logistic
      if (inherits(glm_obj, "basic_glm")) {
        pred_prob <- predict(glm_obj$glm, newdata = test[, features, drop = FALSE], type = "response")
        # threshold 0.5 -> map to factor levels
        levels_target <- levels(proc$train[[target]])
        pred_class <- factor(ifelse(pred_prob >= 0.5, levels_target[2], levels_target[1]), levels = levels_target)
      } else {
        pred_class <- predict(glm_obj, newdata = test[, features, drop = FALSE])
      }
      cm_log <- confusionMatrix(pred_class, test[[target]])
      output$logistic_metrics <- renderPrint({
        cat("=== Logistic Regression Metrics ===\n")
        print(cm_log)
      })
      # append to cm_bind for display
      cm_bind <- list(logistic = as.data.frame(cm_log$table))
    }
    
    # Random Forest predictions
    if (!is.null(mods$rf)) {
      rf_obj <- mods$rf
      pred_class_rf <- predict(rf_obj, newdata = test[, features, drop = FALSE])
      cm_rf <- confusionMatrix(pred_class_rf, test[[target]])
      output$rf_metrics <- renderPrint({
        cat("=== Random Forest Metrics ===\n")
        print(cm_rf)
      })
      cm_bind$rf <- as.data.frame(cm_rf$table)
    }
    
    # Confusion matrix display: if both exist, show them side by side as separate tables in DT
    output$conf_matrix_table <- renderDT({
      # create tabs in a single DT by concatenating with a separator row
      # simpler: show a list: logistic then rf
      all_tables <- list()
      if (!is.null(cm_bind$logistic)) {
        all_tables$Logistic <- cm_bind$logistic
      }
      if (!is.null(cm_bind$rf)) {
        all_tables$RandomForest <- cm_bind$rf
      }
      # create a combined datatable with a section header column
      combined <- data.frame()
      for (nm in names(all_tables)) {
        tbl <- all_tables[[nm]]
        tbl$Model <- nm
        combined <- rbind(combined, tbl)
      }
      datatable(combined, options = list(pageLength = 10, scrollX = TRUE))
    })
    
    # ROC plot: only for binary target
    output$roc_plot <- renderPlot({
      if (length(levels(proc$train[[target]])) != 2) {
        # multiclass ROC skip
        plot.new()
        title("ROC curve: only available for binary target")
        return(NULL)
      }
      cols <- colors() # just for palette
      plot(NULL, xlim = c(0,1), ylim = c(0,1), xlab = "False Positive Rate", ylab = "True Positive Rate", main = "ROC Curves (Test set)")
      abline(0,1, lty = 2, col = "grey")
      legend_items <- c()
      legend_cols <- c()
      i <- 1
      # logistic
      if (!is.null(mods$logistic)) {
        glm_obj <- mods$logistic
        if (inherits(glm_obj, "basic_glm")) {
          pred_prob <- predict(glm_obj$glm, newdata = proc$test[, features, drop = FALSE], type = "response")
        } else {
          pred_prob <- predict(glm_obj, newdata = proc$test[, features, drop = FALSE], type = "prob")
          # choose probability for "event" class: take second level
          lvl <- levels(proc$train[[target]])[2]
          if (lvl %in% colnames(pred_prob)) pred_prob <- pred_prob[, lvl] else pred_prob <- pred_prob[,1]
        }
        roc_obj <- roc(response = proc$test[[target]], predictor = as.numeric(pred_prob), quiet = TRUE)
        lines(1 - roc_obj$specificities, roc_obj$sensitivities, col = "blue", lwd = 2)
        legend_items <- c(legend_items, paste0("Logistic (AUC=", round(auc(roc_obj),3), ")"))
        legend_cols <- c(legend_cols, "blue")
      }
      # rf
      if (!is.null(mods$rf)) {
        rf_obj <- mods$rf
        prob_rf <- predict(rf_obj, newdata = proc$test[, features, drop = FALSE], type = "prob")
        lvl <- levels(proc$train[[target]])[2]
        if (lvl %in% colnames(prob_rf)) prob_for_event <- prob_rf[, lvl] else prob_for_event <- prob_rf[,1]
        roc_rf <- roc(response = proc$test[[target]], predictor = as.numeric(prob_for_event), quiet = TRUE)
        lines(1 - roc_rf$specificities, roc_rf$sensitivities, col = "red", lwd = 2)
        legend_items <- c(legend_items, paste0("RandomForest (AUC=", round(auc(roc_rf),3), ")"))
        legend_cols <- c(legend_cols, "red")
      }
      legend("bottomright", legend = legend_items, col = legend_cols, lwd = 2)
    })
    
    # RF importance plot
    output$rf_importance <- renderPlot({
      if (is.null(mods$rf)) {
        plot.new(); title("Feature importance (Random Forest) — available when Random Forest trained")
        return(NULL)
      }
      rf_obj <- mods$rf$finalModel
      imp <- importance(rf_obj)
      imp_df <- data.frame(Feature = rownames(imp), Importance = imp[,1])
      ggplot(imp_df, aes(x = reorder(Feature, Importance), y = Importance)) +
        geom_bar(stat = "identity") +
        coord_flip() +
        theme_minimal() +
        labs(title = "Random Forest Feature Importance", x = "Feature", y = "Importance")
    })
  })
  
  # Auto-fill manual input when a row is selected from the DT
  observeEvent(input$full_data_rows_selected, {
    req(raw_data())
    sel <- input$full_data_rows_selected
    if (is.null(sel) || length(sel) == 0) return(NULL)
    df <- raw_data()
    row_data <- df[sel, ]
    proc <- processed()
    if (is.null(proc)) return(NULL)
    num_cols <- proc$numeric
    num_cols <- intersect(num_cols, names(row_data))
    for (nc in num_cols) {
      updateNumericInput(session, paste0("num_", nc), value = as.numeric(row_data[[nc]]))
    }
  })
}

shinyApp(ui, server)
