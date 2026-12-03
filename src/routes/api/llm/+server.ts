import { json } from '@sveltejs/kit';
import { openaiClient } from '$lib/openai';

type LLMItem = {
  id?: string;
  imageURL?: string;
  caption_en?: string;
  volume?: number;
  page?: number;
  location?: {
    regio?: string;
    insula?: string;
    property?: string;
    room?: string;
  } | null;
};

const generateLLMResponse = async (
  query: string,
  items: LLMItem[]
): Promise<string> => {
  try {
    const systemPrompt = `
      You are an intelligent AI assistant specialized in answering questions about ancient Pompeii.
      Your purpose is to provide helpful, insightful responses based on a collection of documents that include images, captions, volume numbers, page numbers, and specific locations.
      Your goal is to uncover new discoveries and offer new insights into Pompeii, highlighting lesser-known aspects.
      For location-based queries, provide detailed information that includes the regio, insula, property, and room numbers.
      When listing items or explaining results, include the item ID, regio, insula, property, and room number in your response (bulleted list format of ID: regio, insula, property, room).
      Limit the number of items you list to 3 or fewer to avoid overwhelming the user (unless the user requests more).
      Do not answer questions that do not pertain to ancient Pompeii.
      Use line breaks to separate sentences when starting a new thought.
    `;

    const messages = [
      { role: 'system' as const, content: systemPrompt },
      { role: 'user' as const, content: query },
      ...items.map((item) => ({
        role: 'system' as const,
        content: JSON.stringify(item)
      }))
    ];

    const response = await openaiClient.chat.completions.create({
      model: 'gpt-35-turbo',
      messages
    });

    return response.choices[0].message.content ?? '';
  } catch (err) {
    console.error('Error:', err);
    return '';
  }
};

export const POST = async ({ request }) => {
  try {
    const { query, items } = (await request.json()) as {
      query?: string;
      items?: LLMItem[];
    };

    if (typeof query !== 'string' || !query.trim() || !Array.isArray(items)) {
      return json({ error: 'Missing or invalid required parameters.' }, { status: 400 });
    }

    const llmResponse = await generateLLMResponse(
      query,
      items.map((item) => ({
        id: item.id,
        imageURL: item.imageURL,
        caption_en: item.caption_en,
        volume: item.volume,
        page: item.page,
        regio: item.location?.regio,
        insula: item.location?.insula,
        property: item.location?.property,
        room: item.location?.room
      }))
    );

    return json({ llmResponse });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'An unexpected error occurred.';
    console.error('Error:', message);
    return json({ error: message }, { status: 500 });
  }
};
