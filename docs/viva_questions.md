# Viva Preparation: 40 Questions and Answers

Answers are provided in simple English and Roman Urdu. Adapt them to the actual
training results after running the project.

1. **What is Artificial Intelligence?**  
   **English:** AI is the field of building systems that perform tasks requiring
   abilities such as recognizing patterns or making decisions.  
   **Roman Urdu:** AI aise systems bananay ka field hai jo patterns pehchanne ya
   faislay karne jaisay kaam karte hain.

2. **What is Machine Learning?**  
   **English:** Machine learning lets a program learn patterns from example data
   instead of relying only on manually written rules.  
   **Roman Urdu:** Machine learning mein program misaali data se patterns seekhta
   hai, sirf manually likhay rules par depend nahi karta.

3. **What is Deep Learning?**  
   **English:** Deep learning uses neural networks with multiple layers to learn
   useful representations from data.  
   **Roman Urdu:** Deep learning mein kai layers wale neural networks data se
   mufeed representations seekhte hain.

4. **What is a neural network?**  
   **English:** It is a set of connected computational units whose parameters are
   adjusted during training to reduce prediction error.  
   **Roman Urdu:** Yeh connected computational units ka system hai; training ke
   doran parameters adjust hote hain taake prediction error kam ho.

5. **What is a CNN?**  
   **English:** A convolutional neural network is designed to learn local spatial
   patterns in images.  
   **Roman Urdu:** CNN image ke local spatial patterns, jaise edges aur strokes,
   seekhne ke liye design hota hai.

6. **Why use a CNN for digit images?**  
   **English:** Convolution filters detect strokes and shapes while sharing
   weights across image locations.  
   **Roman Urdu:** Convolution filters mukhtalif jaghon par strokes aur shapes
   detect karte hain aur weights share hote hain.

7. **What does a convolution do?**  
   **English:** It slides a learned filter over an image and computes responses
   that indicate whether a pattern appears nearby.  
   **Roman Urdu:** Yeh learned filter ko image par slide karke response nikalta
   hai ke koi pattern qareeb maujood hai ya nahi.

8. **What are filters in a CNN?**  
   **English:** Filters are learned weight grids that respond to visual patterns
   such as edges, curves, or strokes.  
   **Roman Urdu:** Filters learned weights ke grids hain jo edges, curves ya
   strokes jaisay visual patterns par response dete hain.

9. **What is pooling?**  
   **English:** Pooling reduces feature-map dimensions, lowering computation and
   making features less sensitive to small shifts.  
   **Roman Urdu:** Pooling feature maps ka size kam karta hai, computation bachata
   hai aur choti shifts ka asar kam karta hai.

10. **Why use max pooling?**  
    **English:** Max pooling keeps the strongest activation in a local region,
    preserving prominent detected features.  
    **Roman Urdu:** Max pooling local region ki sab se strong activation rakhta
    hai, yani numaya feature preserve hota hai.

11. **What is ReLU?**  
    **English:** ReLU returns zero for negative input and the input itself for
    positive values; it adds non-linearity efficiently.  
    **Roman Urdu:** ReLU negative value par zero aur positive value par wohi value
    deta hai; yeh efficiently non-linearity add karta hai.

12. **What is softmax used for?**  
    **English:** Softmax converts output scores into a normalized distribution
    over the ten digit classes.  
    **Roman Urdu:** Softmax output scores ko das digit classes ki normalized
    probability distribution mein badalta hai.

13. **What is MNIST?**  
    **English:** MNIST is a dataset of grayscale handwritten digits with ten
    labels and 28-by-28 images.  
    **Roman Urdu:** MNIST handwritten digits ka grayscale dataset hai, is mein
    das labels aur 28×28 images hoti hain.

14. **How many standard MNIST training and test images are there?**  
    **English:** The conventional split has 60,000 training and 10,000 test
    images; this project records the loaded counts at runtime.  
    **Roman Urdu:** Aam split mein 60,000 training aur 10,000 test images hain;
    project loaded counts runtime par record karta hai.

15. **Why normalize pixels?**  
    **English:** Dividing pixel values by 255 scales them to [0, 1], which helps
    keep optimization numerically well behaved.  
    **Roman Urdu:** Pixel ko 255 se divide karne par values [0,1] mein aa jati
    hain, jis se optimization behtar rehti hai.

16. **Why reshape to 28×28×1?**  
    **English:** The final dimension represents the single grayscale channel
    expected by the CNN.  
    **Roman Urdu:** Aakhri dimension grayscale ka aik channel dikhata hai jo CNN
    ko chahiye.

17. **Why convert user images to MNIST-like format?**  
    **English:** Training and inference inputs should have compatible dimensions,
    intensity scale, polarity, and digit placement.  
    **Roman Urdu:** Training aur inference images ka size, intensity scale,
    polarity aur digit ki placement milti-julti honi chahiye.

18. **How does the app handle inverted colors?**  
    **English:** It estimates background brightness from the image border and
    converts the foreground to bright strokes on a dark canvas.  
    **Roman Urdu:** App border se background ki brightness estimate karke digit
    ko dark canvas par bright strokes mein badalta hai.

19. **Why crop and center the digit?**  
    **English:** Centering removes irrelevant margins and makes user images more
    consistent with the training examples.  
    **Roman Urdu:** Crop aur center karne se extra margins hat'tay hain aur user
    image training examples ke qareeb ho jati hai.

20. **What is an epoch?**  
    **English:** One epoch is one pass through all training examples.  
    **Roman Urdu:** Aik epoch ka matlab tamam training examples par aik dafa
    training chalna hai.

21. **What is batch size?**  
    **English:** It is the number of examples processed before the optimizer
    updates model weights.  
    **Roman Urdu:** Batch size woh examples ki tadaad hai jin ke baad optimizer
    model weights update karta hai.

22. **What is an optimizer?**  
    **English:** An optimizer updates trainable parameters using gradients to
    reduce the selected loss.  
    **Roman Urdu:** Optimizer gradients ki madad se trainable parameters update
    karta hai taake loss kam ho.

23. **Why use Adam?**  
    **English:** Adam adapts parameter-wise step sizes using moving estimates of
    gradients and squared gradients.  
    **Roman Urdu:** Adam gradients aur un ke squares ke moving estimates se har
    parameter ka step size adapt karta hai.

24. **What is a loss function?**  
    **English:** Loss measures how far predictions are from the correct labels
    and provides a training objective.  
    **Roman Urdu:** Loss batata hai prediction correct labels se kitni door hai
    aur training ka objective deta hai.

25. **What is sparse categorical cross-entropy?**  
    **English:** It is a classification loss that compares class probabilities
    with integer-encoded labels.  
    **Roman Urdu:** Yeh classification loss probabilities ko integer labels ke
    saath compare karta hai.

26. **What does accuracy measure?**  
    **English:** Accuracy is the fraction of evaluated examples whose predicted
    class matches the true class.  
    **Roman Urdu:** Accuracy evaluated examples ka woh hissa hai jinki predicted
    class asal class ke barabar ho.

27. **What are precision, recall, and F1-score?**  
    **English:** Precision measures correctness among predicted positives; recall
    measures found actual positives; F1 is their harmonic mean.  
    **Roman Urdu:** Precision predicted positives mein correctness hai; recall
    asal positives mein se dhoondhay gaye cases hain; F1 dono ka harmonic mean hai.

28. **What is a confusion matrix?**  
    **English:** It counts true and predicted class pairs, showing which digits
    are correctly or incorrectly classified.  
    **Roman Urdu:** Confusion matrix asal aur predicted class ke pairs count
    karti hai aur batati hai kaun se digits sahi ya ghalat hue.

29. **What is overfitting?**  
    **English:** Overfitting occurs when a model fits training examples well but
    generalizes poorly to unseen examples.  
    **Roman Urdu:** Overfitting mein model training data par bohat acha hota hai
    lekin naye data par generalize nahi karta.

30. **How does dropout help?**  
    **English:** Dropout randomly disables some units during training, discouraging
    excessive reliance on a small set of activations.  
    **Roman Urdu:** Dropout training ke waqt kuch units randomly band karta hai,
    is se model chand activations par hadd se zyada depend nahi karta.

31. **What is a validation split?**  
    **English:** It reserves part of training data to monitor generalization and
    guide choices such as early stopping.  
    **Roman Urdu:** Validation split training data ka hissa alag rakhta hai taake
    generalization monitor ho aur early stopping ka faisla ho.

32. **What is early stopping?**  
    **English:** It stops training when a monitored validation measure no longer
    improves, helping avoid unnecessary epochs and overfitting.  
    **Roman Urdu:** Jab validation measure behtar hona ruk jaye to training rok
    di jati hai, is se extra epochs aur overfitting kam hoti hai.

33. **Why keep a separate test set?**  
    **English:** It estimates performance on data not used to fit model weights
    or tune training progress.  
    **Roman Urdu:** Test set aise data par performance estimate karta hai jo
    weights fit ya training progress tune karne mein istemal nahi hua.

34. **What does a prediction confidence mean here?**  
    **English:** It is the softmax score assigned to the selected class; it is
    not automatically a guarantee that the prediction is correct.  
    **Roman Urdu:** Yeh selected class ka softmax score hai; yeh lazmi nahi ke
    prediction sahi honay ki guarantee ho.

35. **What is TensorFlow/Keras?**  
    **English:** TensorFlow is a machine-learning framework; Keras provides a
    high-level API for defining and training neural networks.  
    **Roman Urdu:** TensorFlow machine-learning framework hai aur Keras neural
    networks define aur train karne ka high-level API hai.

36. **What is Streamlit used for?**  
    **English:** Streamlit turns Python code into an interactive local web
    application with widgets and visualizations.  
    **Roman Urdu:** Streamlit Python code se widgets aur visualizations wali
    interactive local web application banata hai.

37. **Why use SQLite?**  
    **English:** SQLite provides persistent local relational storage without
    requiring a separate database server.  
    **Roman Urdu:** SQLite persistent local relational storage deta hai aur
    alag database server ki zaroorat nahi hoti.

38. **How are uploaded and drawn images processed?**  
    **English:** Both pass through the same preprocessing function before model
    inference, keeping the input convention consistent.  
    **Roman Urdu:** Dono images model se pehle aik hi preprocessing function se
    guzarti hain, is se input convention consistent rehta hai.

39. **How can the project be tested?**  
    **English:** Run the unittest suite to check preprocessing, prediction output
    contract, SQLite behavior, and model artifact handling.  
    **Roman Urdu:** Unittest suite chala kar preprocessing, prediction output,
    SQLite aur model artifact handling check ki ja sakti hai.

40. **What are limitations and future improvements?**  
    **English:** It currently recognizes one MNIST-like digit per image; future
    work could add segmentation, broader handwriting data, and deployment
    safeguards.  
    **Roman Urdu:** Abhi yeh aik MNIST-jaisay digit ko pehchanta hai; future mein
    segmentation, zyada handwriting data aur deployment safeguards add ho sakte hain.
