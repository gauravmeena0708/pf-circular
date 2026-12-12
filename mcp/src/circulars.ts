import { z } from "zod";

const archiveDataUrl = "https://gauravmeena0708.github.io/pf-circular/data/";

const financialYear = z.string().regex(/^(?:\d{4}-\d{4}|Unknown)$/);

export const searchInput = z.object({
	query: z.string().trim().min(1).max(200).describe("Title keywords or a circular number"),
	financial_year: financialYear
		.optional()
		.describe("Financial year, such as 2026-2027, or Unknown"),
	division: z
		.string()
		.trim()
		.min(1)
		.max(100)
		.optional()
		.describe("Exact division name, such as Compliance"),
	limit: z.number().int().min(1).max(20).default(10),
	include_excerpts: z
		.boolean()
		.default(false)
		.describe("Include excerpts from the archive's extracted PDF text when available"),
});

type Circular = {
	title: string;
	circular_no: string;
	date: string;
	division: string;
	english_pdf_link: string | null;
	hindi_pdf_link: string | null;
};

type PdfIndex = Record<string, { ocr_content: string }>;

function normalize(value: string) {
	return value
		.normalize("NFKC")
		.toLowerCase()
		.replace(/&(?:amp|quot|apos|nbsp|lt|gt|#\d+|#x[\da-f]+);/gi, " ")
		.replace(/[^\p{L}\p{M}\p{N}]+/gu, " ")
		.trim();
}

async function readArchiveJson<T>(filename: string): Promise<T> {
	const response = await fetch(new URL(filename, archiveDataUrl), {
		signal: AbortSignal.timeout(12_000),
	});
	if (!response.ok) throw new Error(`${filename} returned HTTP ${response.status}`);
	return response.json<T>();
}

function dateKey(date: string) {
	const match = /^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})$/.exec(date.trim());
	if (!match) return 0;
	const [, day, month, year] = match;
	return Number(year) * 10_000 + Number(month) * 100 + Number(day);
}

function extractExcerpt(text: string, query: string) {
	const clean = text.replace(/\s+/g, " ").trim();
	const match = clean.toLowerCase().indexOf(query.toLowerCase());
	const start = Math.max(0, match - 100);
	const end = start + 600;
	return `${start ? "…" : ""}${clean.slice(start, end).trim()}${clean.length > end ? "…" : ""}`;
}

export async function searchCirculars(input: z.output<typeof searchInput>) {
	const query = normalize(input.query);
	if (!query)
		throw new Error("Enter title keywords or a circular number with letters or digits.");

	const { years } = await readArchiveJson<{ years: string[] }>("metadata.json");
	const selectedYears = input.financial_year
		? years.filter((year) => year === input.financial_year)
		: years;
	const division = input.division?.toLowerCase();
	const queryTerms = query.split(" ");
	const phrase = ` ${query} `;
	const matches = [];

	for (let start = 0; start < selectedYears.length; start += 6) {
		const shards = await Promise.all(
			selectedYears.slice(start, start + 6).map(async (year) => ({
				year,
				circulars: await readArchiveJson<Circular[]>(`circulars-${year}.json`),
			})),
		);

		for (const { year, circulars } of shards) {
			for (const circular of circulars) {
				if (division && circular.division.trim().toLowerCase() !== division) continue;

				const number = normalize(circular.circular_no);
				const title = ` ${normalize(circular.title)} `;
				const searchable = `${title}${number} `;
				if (!queryTerms.every((term) => searchable.includes(` ${term} `))) continue;

				let rank = 0;
				if (number === query) rank = 3;
				else if (` ${number} `.includes(phrase)) rank = 2;
				else if (title.includes(phrase)) rank = 1;
				matches.push({ circular, year, rank, date: dateKey(circular.date) });
			}
		}
	}

	const results = matches
		.sort((a, b) => b.rank - a.rank || b.date - a.date)
		.slice(0, input.limit)
		.map(({ circular, year }) => ({
			financial_year: year,
			title: circular.title,
			circular_no: circular.circular_no,
			date: circular.date,
			division: circular.division,
			english_pdf_link: circular.english_pdf_link,
			hindi_pdf_link: circular.hindi_pdf_link,
		}));

	const response = { total_matches: matches.length, results };
	if (!input.include_excerpts) return response;

	const excerpts = new Map<
		(typeof results)[number],
		{ excerpt: string; excerpt_pdf_link: string }
	>();
	const unavailableYears = [];
	const resultsWithPdfs = results.filter((row) => row.english_pdf_link || row.hindi_pdf_link);
	for (const year of new Set(resultsWithPdfs.map((row) => row.financial_year))) {
		try {
			const index = await readArchiveJson<PdfIndex>(`index-${year}.json`);
			for (const row of resultsWithPdfs.filter((row) => row.financial_year === year)) {
				for (const link of [row.english_pdf_link, row.hindi_pdf_link]) {
					const text = link ? index[link]?.ocr_content?.trim() : undefined;
					if (link && text) {
						excerpts.set(row, {
							excerpt: extractExcerpt(text, input.query),
							excerpt_pdf_link: link,
						});
						break;
					}
				}
			}
		} catch {
			unavailableYears.push(year);
		}
	}

	return {
		...response,
		results: results.map((row) => ({ ...row, ...excerpts.get(row) })),
		...(unavailableYears.length ? { excerpt_unavailable_years: unavailableYears } : {}),
	};
}
