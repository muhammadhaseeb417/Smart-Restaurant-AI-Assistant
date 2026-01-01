import express from "express";
import "dotenv/config";
import { ChatOpenAI } from "@langchain/openai";
import { AgentExecutor, createToolCallingAgent } from "langchain/agents";
import { DynamicStructuredTool } from "@langchain/core/tools";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { z } from "zod";
import path from "path";

const port = 3000;
const app = express();
app.use(express.json());
app.use(express.static("public"));

const __dirname = path.resolve();

// Check if API key is loaded
if (!process.env.OPENROUTER_API_KEY) {
  console.error("❌ ERROR: OPENROUTER_API_KEY is not set in .env file!");
  process.exit(1);
}

console.log("✅ API Key loaded successfully");

// OpenRouter with free Gemini model - CORRECT WAY
const model = new ChatOpenAI({
  modelName: "google/gemini-2.0-flash-exp:free",
  temperature: 0.7,
  apiKey: process.env.OPENROUTER_API_KEY, // Changed from openAIApiKey
  configuration: {
    baseURL: "https://openrouter.ai/api/v1",
    defaultHeaders: {
      "HTTP-Referer": "http://localhost:3000",
      "X-Title": "Restaurant AI Assistant",
    },
  },
});

// Restaurant Menu Tool
const getMenuTool = new DynamicStructuredTool({
  name: "getMenu",
  description:
    "Returns today's menu for the given category (breakfast, lunch, or dinner). Use this tool to answer the user's menu question directly.",
  schema: z.object({
    category: z
      .string()
      .describe("Type of food. Example: breakfast, lunch, dinner"),
  }),
  func: async ({ category }) => {
    const menus = {
      breakfast: "Aloo Paratha, Poha, Masala Chai",
      lunch: "Paneer Butter Masala, Dal Fry, Jeera Rice, Roti",
      dinner: "Veg Biryani, Raita, Salad, Gulab Jamun",
    };

    const result = menus[category.toLowerCase()];
    return (
      result ||
      "No menu found for that category. Available categories are: breakfast, lunch, dinner."
    );
  },
});

const prompt = ChatPromptTemplate.fromMessages([
  [
    "system",
    "You are a helpful restaurant assistant. When users ask about the menu, use the getMenu tool to fetch the information. Always be friendly and helpful. If users ask about desi foods or any general food questions, answer based on your knowledge.",
  ],
  ["human", "{input}"],
  ["placeholder", "{agent_scratchpad}"],
]);

const agent = await createToolCallingAgent({
  llm: model,
  tools: [getMenuTool],
  prompt,
});

const executor = AgentExecutor.fromAgentAndTools({
  agent,
  tools: [getMenuTool],
  verbose: true,
  maxIterations: 3,
  handleParsingErrors: true,
});

app.get("/", (req, res) => {
  res.sendFile(path.join(__dirname, "public", "index.html"));
});

app.post("/api/chat", async (req, res) => {
  const userInput = req.body.input;

  if (!userInput || userInput.trim() === "") {
    return res.status(400).json({ output: "Please enter a message." });
  }

  console.log("User Input:", userInput);

  try {
    const response = await executor.invoke({
      input: userInput,
    });

    console.log("Agent Response:", response);

    res.json({
      output:
        response.output || "I couldn't generate a response. Please try again.",
    });
  } catch (err) {
    console.error("Error details:", err.message);

    let errorMessage = "Sorry, something went wrong. ";

    if (err.message.includes("API key") || err.message.includes("401")) {
      errorMessage += "Please check your OPENROUTER_API_KEY in the .env file.";
    } else if (
      err.message.includes("network") ||
      err.message.includes("fetch")
    ) {
      errorMessage += "Network error. Please check your internet connection.";
    } else if (err.message.includes("rate limit")) {
      errorMessage += "Rate limit exceeded. Please try again in a moment.";
    } else {
      errorMessage += "Please try again later.";
    }

    res.status(500).json({
      output: errorMessage,
    });
  }
});

app.listen(port, () => {
  console.log(`🚀 Server is running on http://localhost:${port}`);
});
