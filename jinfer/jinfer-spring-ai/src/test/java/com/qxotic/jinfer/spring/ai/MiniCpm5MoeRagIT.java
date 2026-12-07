package com.qxotic.jinfer.spring.ai;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.testkit.TestModels;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Locale;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.MessageChatMemoryAdvisor;
import org.springframework.ai.chat.memory.ChatMemory;
import org.springframework.ai.chat.memory.InMemoryChatMemoryRepository;
import org.springframework.ai.chat.memory.MessageWindowChatMemory;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.advisor.RetrievalAugmentationAdvisor;
import org.springframework.ai.rag.generation.augmentation.ContextualQueryAugmenter;
import org.springframework.ai.rag.postretrieval.document.DocumentPostProcessor;
import org.springframework.ai.rag.retrieval.search.VectorStoreDocumentRetriever;
import org.springframework.ai.vectorstore.SimpleVectorStore;

/**
 * Retrieval-augmented generation, every model jinfer's: MiniCPM5 MoE answers, Qwen3-Embedding fills
 * a {@link SimpleVectorStore}, and the Qwen3 reranker runs as the {@link
 * RetrievalAugmentationAdvisor} post-processor. The corpus is invented, so a right answer can only
 * come from retrieval.
 */
@Tag("integration")
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class MiniCpm5MoeRagIT {

    static final String CHAT_REF =
            "hf.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q8_0.gguf";
    static final String EMBED_REF =
            "hf.co/Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf";
    static final String RERANKER_REF =
            "hf.co/mradermacher/Qwen3-Reranker-0.6B-GGUF/Qwen3-Reranker-0.6B.Q8_0.gguf";

    static final List<Document> CORPUS =
            List.of(
                    new Document(
                            "The Varnell Bridge in Ostrava-Kell is repainted ochre every 7 years"
                                    + " by the Kell harbour guild."),
                    new Document("The Varnell Bridge opened in 1893 and is 212 metres long."),
                    new Document(
                            "The Ostrava-Kell marathon route crosses the Varnell Bridge twice."),
                    new Document(
                            "Lake Miravo freezes for an average of 41 days each winter; skating"
                                    + " opens when the ice reaches 12 cm."),
                    new Document(
                            "The Tessaline Library lends books for 19 days; late returns cost 30"
                                    + " cents per day."),
                    new Document(
                            "Quorrin tea is brewed at 82 degrees Celsius for exactly 4 minutes."),
                    new Document(
                            "The Halvern ferry departs from Pier 6 at 07:40 and 16:20 on"
                                    + " weekdays."),
                    new Document("Bellmoor apples are harvested in the second week of October."));

    JinferChatModel chat;
    JinferEmbeddingModel embedding;
    JinferDocumentPostProcessor reranker, gate;
    SimpleVectorStore store;
    ChatClient client;

    @BeforeEach
    void ensureLoaded() {
        if (client != null) return;
        Path chatPath = TestModels.require(CHAT_REF);
        Path embedPath = TestModels.require(EMBED_REF);
        Path rerankerPath = TestModels.require(RERANKER_REF);
        chat =
                JinferChatModel.builder()
                        .modelPath(chatPath)
                        .contextCapacity(8192)
                        .options(
                                JinferChatOptions.builder()
                                        .maxTokens(1024)
                                        .temperature(0.0)
                                        .build())
                        .build();
        embedding =
                JinferEmbeddingModel.builder().modelPath(embedPath).contextCapacity(1024).build();
        reranker =
                JinferDocumentPostProcessor.builder()
                        .modelPath(rerankerPath)
                        .contextCapacity(2048)
                        .topK(1)
                        .build();
        // the verdict is a probability: an off-corpus question keeps nothing
        gate =
                JinferDocumentPostProcessor.builder()
                        .modelPath(rerankerPath)
                        .contextCapacity(2048)
                        .minScore(0.5)
                        .build();
        store = SimpleVectorStore.builder(embedding).build();
        store.add(CORPUS);
        client = ChatClient.builder(chat).build();
    }

    @AfterAll
    void unload() {
        if (gate != null) gate.close();
        if (reranker != null) reranker.close();
        if (embedding != null) embedding.close();
        if (chat != null) chat.close();
    }

    RetrievalAugmentationAdvisor rag(boolean allowEmptyContext, DocumentPostProcessor... post) {
        return RetrievalAugmentationAdvisor.builder()
                .documentRetriever(
                        VectorStoreDocumentRetriever.builder().vectorStore(store).topK(4).build())
                .documentPostProcessors(post)
                .queryAugmenter(
                        ContextualQueryAugmenter.builder()
                                .allowEmptyContext(allowEmptyContext)
                                .build())
                .build();
    }

    @SuppressWarnings("unchecked")
    static List<Document> retrieved(ChatClientResponse response) {
        return (List<Document>)
                response.context().get(RetrievalAugmentationAdvisor.DOCUMENT_CONTEXT);
    }

    @Test
    void answerIsGroundedInRetrievedDocuments() {
        ChatClientResponse r =
                client.prompt()
                        .advisors(rag(true))
                        .user("What colour is the Varnell Bridge painted?")
                        .call()
                        .chatClientResponse();
        String answer = r.chatResponse().getResult().getOutput().getText();
        assertTrue(answer.toLowerCase(Locale.ROOT).contains("ochre"), answer);
        assertTrue(
                retrieved(r).stream().anyMatch(d -> d.getText().contains("ochre")),
                "the grounding document is in the response context: " + retrieved(r));
    }

    @Test
    void rerankerKeepsTheAnsweringDocument() {
        ChatClientResponse r =
                client.prompt()
                        .advisors(rag(true, reranker))
                        .user("How often is the Varnell Bridge repainted?")
                        .call()
                        .chatClientResponse();
        List<Document> docs = retrieved(r);
        assertEquals(1, docs.size(), "the reranker's topK(1) shapes the context: " + docs);
        assertTrue(docs.get(0).getText().contains("every 7 years"), docs.get(0).getText());
        String answer = r.chatResponse().getResult().getOutput().getText();
        assertTrue(
                answer.contains("7") || answer.toLowerCase(Locale.ROOT).contains("seven"), answer);
    }

    @Test
    void emptyContextIsRefusedNotAnswered() {
        ChatClientResponse r =
                client.prompt()
                        .advisors(rag(false, gate))
                        .user("Who wrote the novel Moby-Dick?")
                        .call()
                        .chatClientResponse();
        assertTrue(retrieved(r).isEmpty(), "the gate kept off-corpus documents: " + retrieved(r));
        String answer = r.chatResponse().getResult().getOutput().getText();
        assertFalse(
                answer.toLowerCase(Locale.ROOT).contains("melville"),
                "answered from outside the knowledge base: " + answer);
    }

    @Test
    void ragWithMemoryResolvesAFollowUp() {
        ChatMemory memory =
                MessageWindowChatMemory.builder()
                        .chatMemoryRepository(new InMemoryChatMemoryRepository())
                        .build();
        String first =
                client.prompt()
                        .advisors(MessageChatMemoryAdvisor.builder(memory).build(), rag(true))
                        .advisors(a -> a.param(ChatMemory.CONVERSATION_ID, "ferry"))
                        .user("When does the Halvern ferry leave on weekdays?")
                        .call()
                        .content();
        assertTrue(first.contains("7:40"), first);
        String next =
                client.prompt()
                        .advisors(MessageChatMemoryAdvisor.builder(memory).build(), rag(true))
                        .advisors(a -> a.param(ChatMemory.CONVERSATION_ID, "ferry"))
                        .user("And from which pier does it leave?")
                        .call()
                        .content();
        assertTrue(next.contains("6"), next);
        assertEquals(4, memory.get("ferry").size(), "both turns remembered");
    }

    @Test
    void streamingRagIsGrounded() {
        String streamed =
                String.join(
                        "",
                        client
                                .prompt()
                                .advisors(rag(true))
                                .user("For how many days does the Tessaline Library lend books?")
                                .stream()
                                .content()
                                .collectList()
                                .block(Duration.ofMinutes(10)));
        assertTrue(streamed.contains("19"), streamed);
    }
}
