from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

from app.core.config import get_settings

app = typer.Typer(
    name="rag",
    help="Local Knowledge Base Assistant — ingest documents and ask questions.",
    add_completion=False,
)
console = Console()


@app.command()
def ingest(
    docs_dir: Optional[Path] = typer.Option(
        None,
        "--docs-dir", "-d",
        help="Directory with documents to ingest. Defaults to DOCS_DIR from .env.",
    ),
    reset: bool = typer.Option(
        False,
        "--reset",
        help="Wipe the vector store before ingesting (full re-index).",
    ),
) -> None:
    """Load documents from disk, chunk them, embed, and store in Chroma."""
    from app.services.ingest_service import ingest as run_ingest

    settings = get_settings()
    directory = docs_dir or settings.docs_dir

    console.print(f"\n[bold cyan]Ingesting documents from:[/bold cyan] {directory}")
    if reset:
        console.print("[yellow]⚠ --reset flag set: vector store will be wiped first.[/yellow]")

    with console.status("[cyan]Processing...[/cyan]"):
        result = run_ingest(docs_dir=directory, reset=reset)

    if result.n_documents == 0:
        console.print(
            Panel(
                f"[yellow]No supported documents found in [bold]{directory}[/bold].\n"
                "Add .md, .txt, or .pdf files and run ingest again.[/yellow]",
                title="Nothing to ingest",
            )
        )
        return

    console.print(
        Panel(
            f"[green]✓ Documents loaded:[/green]  {result.n_documents}\n"
            f"[green]✓ Chunks indexed:[/green]   {result.n_chunks}\n"
            f"[green]✓ Time elapsed:[/green]     {result.elapsed_seconds}s",
            title="[bold green]Ingest complete[/bold green]",
        )
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question to ask your knowledge base."),
    top_k: Optional[int] = typer.Option(
        None,
        "--top-k", "-k",
        help="Number of chunks to retrieve. Defaults to RETRIEVAL_TOP_K from .env.",
    ),
    show_chunks: bool = typer.Option(
        False,
        "--show-chunks",
        help="Print the retrieved chunks used to generate the answer.",
    ),
) -> None:
    """Ask a question and get a grounded answer with citations."""
    from app.services.query_service import query as run_query

    console.print(f"\n[bold cyan]Question:[/bold cyan] {question}\n")

    with console.status("[cyan]Retrieving and generating...[/cyan]"):
        result = run_query(question, top_k=top_k)

    console.print(Panel(result.answer, title="[bold green]Answer[/bold green]", padding=(1, 2)))

    if result.citations:
        console.print("\n[bold]Sources:[/bold]")
        for citation in result.citations:
            console.print(f"  [dim]•[/dim] {citation}")

    if show_chunks and result.chunks:
        console.print(Rule("[dim]Retrieved chunks[/dim]"))
        for chunk in result.chunks:
            console.print(
                Panel(
                    chunk.content,
                    title=f"[dim]{chunk.chunk_id}[/dim]",
                    border_style="dim",
                )
            )


@app.command()
def chat(
    top_k: Optional[int] = typer.Option(
        None,
        "--top-k", "-k",
        help="Number of chunks to retrieve per turn. Defaults to RETRIEVAL_TOP_K from .env.",
    ),
    show_chunks: bool = typer.Option(
        False,
        "--show-chunks",
        help="Print the retrieved chunks after each answer.",
    ),
) -> None:
    """Start an interactive conversation session with your knowledge base."""
    from app.services.query_service import query as run_query
    from app.core.models import ConversationTurn

    console.print(
        Panel(
            "[bold cyan]Knowledge Base Chat[/bold cyan]\n"
            "[dim]Type your question and press Enter. Type [bold]sair[/bold] or [bold]exit[/bold] to quit.[/dim]",
            padding=(1, 2),
        )
    )

    history: list[ConversationTurn] = []

    while True:
        try:
            question = console.input("\n[bold cyan]Você:[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Sessão encerrada.[/dim]")
            break

        if not question:
            continue

        if question.lower() in {"sair", "exit", "quit"}:
            console.print("[dim]Sessão encerrada.[/dim]")
            break

        with console.status("[cyan]Pensando...[/cyan]"):
            result = run_query(question, top_k=top_k, history=history)

        console.print(
            Panel(result.answer, title="[bold green]Assistente[/bold green]", padding=(1, 2))
        )

        if result.citations:
            console.print("[bold]Fontes:[/bold]")
            for citation in result.citations:
                console.print(f"  [dim]•[/dim] {citation}")

        if show_chunks and result.chunks:
            console.print(Rule("[dim]Chunks recuperados[/dim]"))
            for chunk in result.chunks:
                console.print(
                    Panel(
                        chunk.content,
                        title=f"[dim]{chunk.chunk_id}[/dim]",
                        border_style="dim",
                    )
                )

        # Append the turn to history for the next iteration
        history.append(ConversationTurn(question=question, answer=result.answer))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
