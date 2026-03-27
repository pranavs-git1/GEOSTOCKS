import { NextRequest, NextResponse } from 'next/server';

const SECTORS = ['airlines', 'banking', 'defense', 'energy', 'semiconductors'];

function needsWebSearch(query: string): boolean {
  const webKeywords = [
    'news', 'latest', 'today', 'current', 'now', 'recent', 'happening',
    'price', 'war', 'conflict', 'sanction', 'attack', 'crisis', 'market today',
    'stock price', 'what is', 'who is', 'where is',
  ];
  const q = query.toLowerCase();
  return webKeywords.some(k => q.includes(k));
}

async function tavilySearch(query: string, key: string): Promise<string> {
  try {
    const res = await fetch('https://api.tavily.com/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        api_key: key,
        query,
        search_depth: 'basic',
        include_answer: true,
        include_images: false,
        max_results: 4,
      }),
    });
    if (!res.ok) return '';
    const data = await res.json();
    const snippets = (data.results as { title: string; content: string }[])
      .slice(0, 4)
      .map(r => `**${r.title}**\n${r.content.slice(0, 300)}`)
      .join('\n\n');
    return `### Live Web Results\n${snippets}`;
  } catch {
    return '';
  }
}

async function callOpenRouter(openRouterKey: string, systemPrompt: string, userContent: string, attempt = 0): Promise<string> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 25000);
  try {
    const res = await fetch('https://openrouter.ai/api/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${openRouterKey}`,
        'Content-Type': 'application/json',
        'HTTP-Referer': 'https://geostocks.vercel.app',
        'X-Title': 'GEOSTOCKS Dashboard',
      },
      body: JSON.stringify({
        model: 'openai/gpt-4o-mini',
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: userContent },
        ],
        temperature: 0.4,
        max_tokens: 600,
      }),
      signal: controller.signal,
    });
    clearTimeout(timeout);
    if (!res.ok) throw new Error(`status ${res.status}`);
    const data = await res.json();
    return data.choices?.[0]?.message?.content ?? 'No response generated.';
  } catch (err) {
    clearTimeout(timeout);
    if (attempt < 2) {
      await new Promise(r => setTimeout(r, 800 * (attempt + 1)));
      return callOpenRouter(openRouterKey, systemPrompt, userContent, attempt + 1);
    }
    throw err;
  }
}

export async function POST(request: NextRequest) {
  try {
    const { query, context: pageContext } = await request.json();
    if (!query?.trim()) {
      return NextResponse.json({ error: 'Query is required' }, { status: 400 });
    }

    const openRouterKey = process.env.OPENROUTER_API_KEY;
    const tavilyKey = process.env.TAVILY_API_KEY;

    if (!openRouterKey) {
      return NextResponse.json({ error: 'OPENROUTER_API_KEY not set' }, { status: 500 });
    }

    let webContext = '';
    if (tavilyKey && needsWebSearch(query)) {
      webContext = await tavilySearch(query, tavilyKey);
    }

    const systemPrompt = `You are a sharp, concise financial analyst assistant embedded in GEOSTOCKS — an AI-powered geopolitical stock prediction platform.

The platform uses XGBoost/LightGBM ensemble models trained on GDELT geopolitical events, Guardian news sentiment, and FRED macroeconomic data to predict sector stock movements over 3-day and 7-day horizons. Sectors covered: ${SECTORS.join(', ')}.

Model performance: Defense 7d CV accuracy 62.9% AUC 0.776. Semiconductors 7d CV accuracy 67.6% AUC 0.731. Energy 7d AUC 0.757. Ranker hit rate 73.9%, Sharpe ratio 6.64.

Answer in 2-4 sentences. Use bullets only when listing 3+ items. Be direct like a Bloomberg analyst. If web results are provided below, incorporate them naturally. Reference the page context if provided.`;

    const userContent = [
      pageContext ? `[User is viewing: ${pageContext}]\n` : '',
      webContext ? `${webContext}\n\n` : '',
      query,
    ].filter(Boolean).join('');

    const answer = await callOpenRouter(openRouterKey, systemPrompt, userContent);
    return NextResponse.json({ answer, usedWebSearch: !!webContext });


  } catch (error) {
    console.error('Chat API error:', error);
    return NextResponse.json({ error: 'Failed to get response. Please try again.' }, { status: 500 });
  }
}
