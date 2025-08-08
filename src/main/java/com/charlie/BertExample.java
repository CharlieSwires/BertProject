package com.charlie;

import ai.djl.Application;
import ai.djl.Model;
import ai.djl.ModelException;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.types.Shape;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ModelZoo;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.training.util.ProgressBar;
import ai.djl.translate.TranslateException;
import ai.djl.translate.Translator;
import ai.djl.translate.TranslatorContext;
import ai.djl.translate.Batchifier;
import java.io.IOException;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.List;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping(path = "engine")
public class BertExample {

   @GetMapping(path = "left")
   public void Go() throws IOException, ModelException, TranslateException {
	   Criteria<String, float[]> criteria = Criteria.builder()
		        .setTypes(String.class, float[].class)
		        .optModelUrls("djl://ai.djl.huggingface.pytorch/sentence-transformers/all-MiniLM-L6-v2")
		        .optEngine("PyTorch")
		        .optProgress(new ProgressBar())
		        .build();

		try (ZooModel<String, float[]> model = ModelZoo.loadModel(criteria);
		     Predictor<String, float[]> predictor = model.newPredictor()) {

		    String sentence = "The quick brown fox jumps over the lazy dog.";
		    float[] embedding = predictor.predict(sentence);

		    System.out.println("Sentence embedding (first 10 values):");
		    for (int i = 0; i < Math.min(10, embedding.length); i++) {
		        System.out.printf("%.4f ", embedding[i]);
		    }
		}
   }
}