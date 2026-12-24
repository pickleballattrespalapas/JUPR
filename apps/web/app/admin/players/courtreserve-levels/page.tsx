import { notFound } from "next/navigation";
import { requireAdminWorkspace } from "@/lib/adminWorkspaceServer";
import { getAdminPlayerEditorApiBaseUrl } from "@/lib/adminPlayerEditorApi";
import LevelReview from "./LevelReview";

export default async function CourtReserveLevelsPage() {
  const { clubId } = await requireAdminWorkspace();
  if (clubId !== "tres_palapas") notFound();
  return <LevelReview clubId={clubId} apiBase={getAdminPlayerEditorApiBaseUrl()} />;
}
