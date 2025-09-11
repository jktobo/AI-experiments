from langchain_openai import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

from langchain.agents import load_tools
from langchain.agents import initialize_agent
from langchain.agents import AgentType

from dotenv import load_dotenv

load_dotenv()

def generate_pet_name(animal_type, pet_color):
    llm = OpenAI(model="gpt-3.5-turbo-instruct", temperature=0.7)

    prompt_template_name = PromptTemplate(
        input_variables=['animal_type', 'pet_color'],
        template="I have a {animal_type} pet and I want a cool name for it, it is {pet_color} in color. Suggest me five cool names for my pet."
    )

    name_chain = LLMChain(llm=llm, prompt=prompt_template_name, output_key="pet_name")

    response = name_chain.invoke({'animal_type': animal_type, 'pet_color': pet_color})
    
    return response

def langchain_agent():
    llm = OpenAI(temperature=0.5)

    # from langchain_community.agent_toolkits.load_tools import load_tools

    tools = load_tools(["wikipedia", "llm-math"], llm = llm)

    agent = initialize_agent(
        tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True
    )

    result = agent.run(
        "First, find the average lifespan of a dog from Wikipedia. Then, multiply that number by 3."
    )
    # result = agent.run(
    #     "What is the average age of a dog? Multiply the age by 3"
    # )

    print(result)

if __name__ == "__main__":
    langchain_agent()
    # print(generate_pet_name("cow", "black"))
