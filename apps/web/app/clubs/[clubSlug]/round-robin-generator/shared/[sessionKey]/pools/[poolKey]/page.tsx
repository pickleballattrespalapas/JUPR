import { ManagedPool } from "@/components/WorldCupPools";

type Props = { params: Promise<{ clubSlug: string; sessionKey: string; poolKey: string }> };

export default async function WorldCupManagerPage({ params }: Props) {
  const { clubSlug, sessionKey, poolKey } = await params;
  return <ManagedPool key={JSON.stringify([clubSlug, sessionKey, poolKey])}
    apiBase={process.env.JUPR_API_BASE_URL || process.env.NEXT_PUBLIC_JUPR_API_BASE_URL || null}
    clubId={clubSlug} sessionKey={sessionKey} poolKey={poolKey} />;
}
