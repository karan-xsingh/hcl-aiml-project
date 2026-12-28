# Report outline and viva preparation

## Report chapters (about 25 to 40 pages)
1. **Abstract** (half a page): problem, method, key numbers, conclusion.
2. **Introduction:** why manual inspection is slow and inconsistent; objectives; scope.
3. **Literature review:** CNNs for defect detection, transfer learning, Grad-CAM, anomaly detection (PatchCore), MVTec AD. Cite 8 to 12 papers.
4. **Dataset:** source, classes, counts, image properties, train/validation/test split, leakage check result.
5. **Methodology:** preprocessing, augmentation, EfficientNet-B0, class weights, loss, optimizer, early stopping, Grad-CAM, decision band.
6. **Implementation:** system architecture diagram, code structure, app, API, Docker.
7. **Experiments and results:** main metrics, confusion matrix, ROC, model comparison table, robustness plots, calibration, cost analysis, failure cases.
8. **Discussion:** what worked, limits (one part type, controlled lighting), leakage caveat, why recall matters.
9. **Conclusion and future work.**
10. **References and appendix** (code listing, extra plots).

## Questions to be ready for
1. **Why EfficientNet-B0?** Strong accuracy for its size; compared with ResNet18, MobileNetV3 and a scratch CNN in `compare_models.py`.
2. **What is transfer learning?** Starting from ImageNet weights so the network already knows edges and textures, then fine-tuning on castings. Needs far less data.
3. **Why class weights?** Defective and good parts are imbalanced; weights stop the model favouring the majority class.
4. **Why F1 and recall instead of accuracy?** A missed defect ships a bad part; accuracy hides that.
5. **What does Grad-CAM do?** Uses gradients of the defect score with respect to the last conv layer to build a heatmap of the regions that drove the decision.
6. **Is 99.6% realistic?** Only on this controlled dataset. That is why the project includes a leakage check and a robustness test. Quote their results.
7. **What is data leakage?** Near-identical images in both train and test, which inflates scores. Checked with perceptual hashing.
8. **What is calibration?** Whether a predicted 90% really means right 90% of the time. Measured with a reliability diagram and ECE.
9. **Why a review band?** Uncertain parts go to a human, cutting errors on automatic decisions (review curve in `analyze.py`).
10. **How was the threshold chosen?** From a cost model: a missed defect costs far more than a false alarm.
11. **What did the model miss and why?** Show the failure-case figure and explain each one.
12. **How would you deploy it?** FastAPI in Docker, ONNX for fast CPU inference, camera on the line.
13. **What would you do with only a few defect images?** Anomaly detection trained on good parts only (PatchCore).
14. **What are the limits?** One part type, one camera setup, needs retraining for new products.
15. **What did you personally build?** Be able to walk through every file in the structure table and run any script live.

Tip: run every script yourself at least once and read its printed output, so you can explain each number on the slides.
